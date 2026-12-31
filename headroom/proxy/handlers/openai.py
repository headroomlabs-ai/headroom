"""OpenAI handler mixin for HeadroomProxy.

Contains all OpenAI Chat Completions, Responses API, and passthrough handlers.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import copy
import functools
import hashlib
import json
import logging
import os
import re
import ssl
import threading
import time
import uuid
from collections import Counter, OrderedDict, deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from datetime import datetime
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NoReturn
from urllib.parse import quote, unquote, urlparse

from headroom.ccr.history_index import HistoryIndex
from headroom.ccr_files import bind_file_session, bind_http_file_session
from headroom.exceptions import StorageError
from headroom.log_safety import describe_exception, safe_id
from headroom.proxy.conversation_savings import (
    ConversationSavings,
    get_conversation_savings,
    savings_conversation_key,
    turn_conversation_key,
)
from headroom.proxy.handlers._failure_logging import log_hook_failure, log_request_failure
from headroom.proxy.helpers import (
    COMPRESSION_TIMEOUT_SECONDS,
    RequestBodyTooLarge,
    _headroom_bypass_enabled,
    _path_for_log,
    apply_openai_api_key_fallback,
    extract_tags,
    gateway_kompress_setting,
    invalid_request_body_message,
    jitter_delay_ms,
    project_key_strategy_from_config,
    refuse_if_over_budget,
    resolve_context_limit,
    sanitize_forwarded_response_headers,
    upstream_text_for_log,
)
from headroom.proxy.identity import resolve_memory_identity
from headroom.proxy.loopback_guard import (
    effective_request_scheme,
    is_loopback_host,
    normalize_http_scheme,
    origin_http_scheme,
)
from headroom.proxy.memory_scope import (
    InjectedMemory,
    capture_injected_memory,
    max_frozen_messages_for_injected_memory,
    message_token_counts_for_stripped_snapshot,
    resolve_memory_scope,
    strip_injected_memory_for_snapshot,
)
from headroom.proxy.modes import is_cache_mode
from headroom.proxy.output_verbosity_policy import STEERING_SENTINEL, STEERING_SUFFIX
from headroom.proxy.provider_usage import (
    anthropic_cache_ttl_buckets,
    billed_input_for_provider,
    billed_input_from_usage,
    usage_int,
)
from headroom.proxy.rate_limit_identity import rate_limit_identity
from headroom.proxy.readiness import WARMING_LABEL as READINESS_WARMING_LABEL
from headroom.proxy.savings import ItemMeasure, get_item_ledger, prefix_key, responses_items
from headroom.proxy.savings_attribution import SAVINGS_ATTRIBUTION_TAG, drain_scope_savings
from headroom.proxy.savings_attribution import accumulate as accumulate_savings
from headroom.proxy.savings_attribution import from_tags as savings_from_tags
from headroom.proxy.semantic_cache_key_policy import compute_request_cache_partition
from headroom.proxy.stage_timer import StageTimer, emit_stage_timings_log
from headroom.proxy.tenant_key import get_current_tenant_key
from headroom.proxy.tool_schema_savings_policy import (
    TURN_HOOK_SYSTEM_SAVED_TAG,
    accumulate_tool_schema_tags,
    hook_tool_counts,
    net_hook_tool_saving,
    tool_schema_saved_from_tags,
    tools_before_hook,
)
from headroom.proxy.turn_hooks import (
    conversation_from,
    count_system_tokens,
    run_responses_create_hooks,
)
from headroom.proxy.turn_telemetry import (
    begin_turn,
    capturing_turn,
    note_cache_attribution,
    responses_conversation,
)
from headroom.proxy.upstream_guard import (
    bind_upstream_client,
    guarded_pin,
    is_safe_upstream_url,
    is_safe_upstream_url_async,
    proxied_destination_listed,
    upstream_client_key,
)
from headroom.proxy.ws_headers import WS_HOP_BY_HOP_HEADERS
from headroom.proxy.ws_session_registry import (
    TerminationCause,
    WebSocketSessionRegistry,
    WSSessionHandle,
)

if TYPE_CHECKING:
    from fastapi import Request, WebSocket
    from fastapi.responses import JSONResponse, Response, StreamingResponse

    from headroom.proxy.cost import CostTracker

import httpx

from headroom.agent_savings import proxy_pipeline_kwargs
from headroom.cache.prefix_replay import (
    memo_tenant,
    prefix_replay_enabled,
    replay_apply,
    skipped_in_replay,
)
from headroom.ccr.marker_resolution import resolve_markers_in_response
from headroom.ccr.tool_calls import CCR_TOOL_NAME, has_ccr_retrieve_tool
from headroom.ccr.unredeemable import restore_unredeemable_markers, retrieval_tool_offered
from headroom.config import ReadLifecycleConfig, is_tool_excluded, unwrap_tool_call_name
from headroom.copilot_auth import (
    apply_copilot_api_auth,
    build_copilot_upstream_url,
    copilot_nes_base_url,
    is_copilot_api_url,
)
from headroom.pipeline import PipelineStage, summarize_routing_markers
from headroom.providers.codex.project_context import CodexProjectContextResolver
from headroom.providers.codex.responses import (
    codex_responses_http_url,
    codex_responses_websocket_url,
    has_chatgpt_account_header,
)
from headroom.providers.codex.runtime import (
    decode_openai_bearer_payload,
)
from headroom.providers.codex.runtime import (
    resolve_codex_routing_headers as _resolve_codex_routing_headers,
)
from headroom.providers.copilot import model_prefers_responses_api
from headroom.providers.grok.runtime import DEFAULT_API_URL as XAI_API_URL
from headroom.providers.proxy_targets import route_grok_to_xai
from headroom.proxy import public_errors
from headroom.proxy.auth_mode import (
    classify_auth_mode,
    classify_client,
    is_identified_codex_client,
    should_stamp_codex_client,
)
from headroom.proxy.buffered_ccr_response import (
    DEFAULT_BUFFERED_CCR_GRACE_SECONDS,
    OPENAI_ERROR_FORMAT,
    OPENAI_RESPONSES_ERROR_FORMAT,
    buffered_ccr_asgi_call,
)
from headroom.proxy.compression_decision import CompressionDecision
from headroom.proxy.cost import header_safe_transforms
from headroom.proxy.handlers._debug_dump import (
    _debug_dump_mode,
    _redact_debug_value,
    redact_dump_headers,
    write_owner_only_json,
)
from headroom.proxy.handlers.streaming import _stream_outcome_status
from headroom.proxy.image_isolation import run_image_compression_isolated
from headroom.proxy.outcome import RequestOutcome
from headroom.proxy.output_shaper import shaper_enabled_for, steering_allowed_for
from headroom.proxy.passthrough import (
    CUSTOM_BASE_PROVIDER,
    is_openai_compatible_passthrough,
    is_opencode_zen_base,
    provider_label_from_model,
)
from headroom.proxy.passthrough import (
    custom_base_passthrough_telemetry as _custom_base_passthrough_telemetry,
)
from headroom.proxy.project_context import (
    classify_project,
    get_current_project,
    set_current_project,
)
from headroom.proxy.retrieval_stream import body_carries_ccr_marker
from headroom.proxy.tenant_key import resolve_tenant_key, set_request_tenant_key
from headroom.proxy.thinking_tokens import ThinkingTokens, extract_from_usage
from headroom.proxy.token_counting import gemini_output_tokens
from headroom.proxy.upstream_watchdog import gateway_timeout_status, is_watchdog_timeout

logger = logging.getLogger("headroom.proxy")

# A valid Responses WebSocket stream_id (OpenAI websocket-mode guide).
_WS_STREAM_ID_RE = re.compile(r"[A-Za-z0-9_.-]{1,256}")
# The queue for creates whose stream_id upstream refuses; no valid id matches.
_WS_MALFORMED_LANE = "<malformed stream_id>"

# POST sub-paths a passthrough forwards that the provider bills; GET and
# metadata calls are not listed, so they keep working once the budget is spent.
_BILLABLE_PASSTHROUGH_SUFFIXES = (
    "/completions",
    "/embeddings",
    "/images/generations",
    "/images/edits",
    "/images/variations",
    "/audio/speech",
    "/audio/transcriptions",
    "/audio/translations",
    ":embedContent",
    ":batchEmbedContents",
)
_OPENAI_RESPONSES_UNIT_CACHE_MAX_ENTRIES = 10_000
_OPENAI_RESPONSES_TOOL_CONTEXT_LIMIT = 512
_OPENAI_RESPONSES_UNIT_CACHE_VERSION = "openai_responses_unit_v1"
_OPENAI_RESPONSES_UNIT_PARALLELISM_ENV = "HEADROOM_TOOL_OUTPUT_COMPRESSION_PARALLELISM"
_OPENAI_RESPONSES_UNIT_PARALLELISM_DEFAULT = 4
_OPENAI_RESPONSES_UNIT_PARALLELISM_MAX = 16
_OPENAI_RESPONSES_UNIT_CACHE_INIT_LOCK = threading.RLock()
_OPENAI_RESPONSES_UNIT_EXECUTOR_LOCK = threading.RLock()
_OPENAI_RESPONSES_UNIT_EXECUTOR: ThreadPoolExecutor | None = None
_CODEX_WS_COMPRESSION_TIMEOUT_SECONDS = 5.0
# The WS->HTTP fallback streams SSE, so `read` is the gap BETWEEN events, not a
# cap on the whole response: 120s of silence from a live Codex turn means the
# upstream is gone, not thinking. That is this path's own bound and is
# deliberately tighter than the generic request timeout. The other three phases
# are not this path's business and come from ProxyConfig.
_WS_HTTP_FALLBACK_READ_TIMEOUT_SECONDS = 120.0
_CCR_HASH_RE = re.compile(
    r"(?:Retrieve (?:more|original): hash=|<<ccr:)([a-fA-F0-9]{12,24})(?=[^a-fA-F0-9]|$)"
)
_BARE_CCR_HASH_RE = re.compile(r"[a-fA-F0-9]{12,24}")


def _leading_system_item(items: Any) -> dict[str, Any] | None:
    """A Responses ``input``'s leading system or developer item, if it has one."""
    first = items[0] if isinstance(items, list) and items else None
    if isinstance(first, dict) and first.get("role") in ("system", "developer"):
        return first
    return None


def _split_steering(instructions: Any) -> tuple[Any, str | None]:
    """``instructions`` as (the client's part, the output shaper's tail block).

    The shaper appends its block after the client's text, or sends it alone.
    Without exactly one block at the tail, all of it is the client's and the
    block is None; with only the block, the client's part is None.
    """
    if not isinstance(instructions, str):
        return instructions, None
    text = instructions.strip()
    start = text.rfind(STEERING_SENTINEL)
    if start < 0 or not text.endswith(STEERING_SUFFIX) or text.count(STEERING_SENTINEL) != 1:
        return instructions, None
    return text[:start].rstrip() or None, text[start:]


def _system_item_index(items: Any, item: dict[str, Any]) -> int | None:
    """Where ``item`` (the input's system or developer item) is in ``items``
    now that hooks ran, or ``None`` if a hook removed it."""
    candidates = items if isinstance(items, list) else []
    # The item itself first: a hook may also have added a copy of it.
    index = next((i for i, c in enumerate(candidates) if c is item), None)
    if index is None:
        index = next(
            (
                i
                for i, c in enumerate(candidates)
                if isinstance(c, dict)
                and c.get("role") == item.get("role")
                and c.get("content") == item.get("content")
            ),
            None,
        )
    return index


def _with_system_baseline(items: Any, item: dict[str, Any], baseline: Any, system: Any) -> Any:
    """``items`` as their delta is booked: with ``item`` back at its ``baseline``
    content when a hook's ``system`` differs from it. That system is written over
    the item and booked as a system delta, so the item's own edit is not sent."""
    if system == baseline:
        return items
    index = _system_item_index(items, item)
    if index is None:
        return items
    return [*items[:index], {**items[index], "content": baseline}, *items[index + 1 :]]


def _write_responses_system(
    body: dict[str, Any],
    item_key: str | None,
    item: dict[str, Any] | None,
    system: Any,
    *,
    proxy_steering: bool,
) -> bool:
    """Put a turn hook's ``system`` back where it was read from, and say if it was.

    With ``item``, into that item of ``body[item_key]``, found again because a hook
    may have rebuilt or reordered the list; if it is gone nothing is written, so the
    model never gets two prompts. Otherwise into ``instructions``, keeping the output
    shaper's block when ``proxy_steering`` says the proxy added it. ``None`` removes it: an item without content is rejected upstream.
    """
    if item is not None:
        items = body.get(item_key) if item_key else None
        candidates = items if isinstance(items, list) else []
        index = _system_item_index(candidates, item)
        if index is not None:
            if system is None:
                body[item_key] = items[:index] + items[index + 1 :]
            else:
                candidates[index]["content"] = system
            return True
        logger.warning("turn hook rewrote a system prompt whose input item is gone; not sent")
        return False
    steering = _split_steering(body.get("instructions"))[1] if proxy_steering else None
    if steering is not None:
        body["instructions"] = steering if system is None else f"{system}\n\n{steering}"
    elif system is None:
        body.pop("instructions", None)
    else:
        body["instructions"] = system
    return True


def _response_ccr_hashes(messages: list[dict[str, Any]], markers: list[str]) -> list[str]:
    """Return the distinct retrievable CCR hashes exposed by a response.

    ``TransformResult.markers_inserted`` is not a hash-only collection: it can
    also contain tool-digest and stable-prefix metadata. Extract only supported
    CCR retrieval markers, then scan the rendered messages because row-drop and
    recursive JSON paths can embed a marker without registering it separately.
    """
    hashes: list[str] = []
    seen: set[str] = set()

    def collect(value: Any, *, allow_bare_hash: bool = False) -> None:
        if isinstance(value, str):
            candidates = [value] if allow_bare_hash and _BARE_CCR_HASH_RE.fullmatch(value) else []
            candidates.extend(match.group(1) for match in _CCR_HASH_RE.finditer(value))
            for candidate in candidates:
                normalized = candidate.lower()
                if normalized not in seen:
                    seen.add(normalized)
                    hashes.append(normalized)
            return
        if isinstance(value, dict):
            for child in value.values():
                collect(child)
            return
        if isinstance(value, list):
            for child in value:
                collect(child)

    for marker in markers:
        collect(marker, allow_bare_hash=True)
    collect(messages)
    return hashes


def _responses_session_header(headers: Any) -> str | None:
    """The conversation id a Responses client sends as a header (Codex sends
    ``session_id``), on HTTP and on the WebSocket upgrade alike."""
    return (
        headers.get("conversation_id")
        or headers.get("session_id")
        or headers.get("x-headroom-session-id")
    )


def _compress_caller_scope(request: Any) -> str | None:
    """The caller identity ``/v1/compress`` partitions derived sessions by.

    An installed identity resolver's principal, else the proxy-token identity
    (or the loopback user). Every caller behind one gateway that presents one
    proxy token shares this scope, so it separates gateways and tenants, not
    the gateway's own end users; a ``gateway.principal`` contract field
    (planned, contract v2) will narrow it to the end user. ``None`` when a
    resolver is installed but names no principal: the caller then gets no
    derived session at all.
    """
    from headroom.proxy.identity import UnresolvedPrincipalError, resolve_authenticated_principal

    try:
        return resolve_authenticated_principal(request) or resolve_memory_identity(request)
    except UnresolvedPrincipalError:
        logger.debug("compress: identity resolver named no principal; no derived session")
        return None


def _leading_system(body: dict[str, Any]) -> Any:
    """The system prompt: Anthropic's top-level field, else the leading run of
    system messages (later ones are reminders interleaved into the history)."""
    if body.get("system") is not None:
        return body.get("system")
    leading = []
    for message in body.get("messages") or ():
        if not isinstance(message, dict) or message.get("role") != "system":
            break
        leading.append(message.get("content"))
    return leading


def _first_user_message(body: dict[str, Any]) -> Any:
    for message in body.get("messages") or ():
        if isinstance(message, dict) and message.get("role") == "user":
            return message.get("content")
    return None


def _session_ccr_ttl(tracker: Any) -> float:
    """How long a compress session keeps the CCR originals behind its markers:
    one and a half retention periods, both for entries a turn creates and for
    those :func:`_renew_session_ccr` renews. The renewal check runs at most once
    per half period, and the next one comes at the latest one period after the
    throttle lets it run, so an entry created right after a check still lives
    until the next check."""
    return tracker.retention_seconds() * 1.5


def _renew_session_ccr(tracker: Any, messages: list[dict[str, Any]]) -> None:
    """Keep the CCR originals behind ``messages``' markers alive as long as the
    session is: a session replays its earlier markers for as long as it stays
    active, which can be longer than those entries were stored for. Checks at
    most once per half retention period, so a busy session does not re-read
    every entry each turn, unless the retention grew since the last check
    (entries renewed for the shorter period would expire first)."""
    retention = tracker.retention_seconds()
    now = time.time()
    if now - tracker.ccr_renewed_at < retention / 2 and retention <= tracker.ccr_renewed_for:
        return
    from headroom.cache.compression_store import get_compression_store
    from headroom.transforms.content_router import _ccr_marker_hashes

    hashes = _ccr_marker_hashes(json.dumps(messages))
    if hashes:
        try:
            get_compression_store().renew(hashes, _session_ccr_ttl(tracker))
        except StorageError as exc:
            # The entries keep their old expiry; the next turn tries again.
            logger.warning("session CCR renewal failed: %s", describe_exception(exc))
            return
    tracker.ccr_renewed_at = now
    tracker.ccr_renewed_for = retention


def _derived_compress_session_id(
    request: Any, body: dict[str, Any], model: str, *, affinity: bool
) -> str | None:
    """A ``/v1/compress`` session id for a gateway turn that sent none.

    Claude Code stamps ``x-claude-code-session-id`` on every request of a
    session, so a gateway that forwards client headers gets session mode (the
    frozen, byte-replayed prefix) the way the proxy door does. A gateway that
    declares ``session_affinity: true`` gets it without the header: it pins
    the conversation to this replica (or shares the session store), which is
    what replaying earlier turns needs. The header is
    shared by a session's subagents and is client-chosen, so it is never the
    key on its own: the id hashes the caller scope (:func:`_compress_caller_scope`),
    model, system prompt (without Claude Code's per-request attribution
    block, :func:`~headroom.cache.prefix_tracker.session_key_system`), the
    tools that count toward the prompt-cache key, the header and the
    conversation's first user message. Cache-control placement is ignored, so
    the id is stable across a conversation's turns.

    Two conversations that still collide (same scope, prompt, tools, header
    and opening message) cannot blend: a turn whose transcript does not
    extend the session's stored one resets the session first (see
    ``handle_compress``). Returns ``None`` (stay stateless) without a usable
    header or declared affinity, or without a caller scope.
    """
    from headroom.cache.prefix_tracker import (
        cache_key_tools,
        segment_fingerprint,
        session_key_system,
    )

    header = request.headers.get("x-claude-code-session-id")
    if not isinstance(header, str) or not header.strip() or len(header) > 256:
        header = None
    if header is None and not affinity:
        return None
    scope = _compress_caller_scope(request)
    if scope is None:
        return None
    material = [
        scope,
        model,
        header,
        segment_fingerprint(session_key_system(_leading_system(body))),
        segment_fingerprint(cache_key_tools(body.get("tools"))),
        segment_fingerprint(_first_user_message(body)),
    ]
    digest = hashlib.sha256(json.dumps(material, ensure_ascii=False).encode("utf-8", "ignore"))
    return "derived-" + digest.hexdigest()[:32]


# How many forks of one derived id a conversation follows before it settles
# for the last one (whose turn then resets on divergence).
_DERIVED_FORK_DEPTH = 4


def _derived_session_fork(
    session_id: str, messages: list[dict[str, Any]], stored_history: Any
) -> str:
    """The derived session this transcript belongs to: ``session_id`` itself,
    or a fork of it when another conversation already holds that id.

    ``stored_history(session_id)`` returns the original messages the session
    last recorded (empty when it has none). A transcript that does not extend
    them is a different conversation behind the same derived id (an identical
    opening turn); it moves to a fork keyed by its own messages up to the
    first one that differs. That prefix never changes for either
    conversation, so every turn, on any replica, finds the same fork, and the
    two keep their frozen prefixes instead of resetting each other. This runs
    before the session's locks, so it is advisory: the turn re-checks under
    the locks and resets on a divergence it still finds.
    """
    from headroom.cache.prefix_tracker import (
        RELATION_DIVERGED,
        classify_history_relation,
        segment_fingerprint,
    )

    for _ in range(_DERIVED_FORK_DEPTH):
        stored = stored_history(session_id)
        if not stored or classify_history_relation(messages, stored).kind != RELATION_DIVERGED:
            return session_id
        differs = next(
            (
                i
                for i, (ours, theirs) in enumerate(zip(messages, stored))
                if segment_fingerprint(ours) != segment_fingerprint(theirs)
            ),
            min(len(messages), len(stored)) - 1,
        )
        material = f"{session_id}\x00{segment_fingerprint(messages[: differs + 1])}"
        session_id = "derived-" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]
    return session_id


def _codex_ws_compression_timeout_seconds() -> float:
    return min(COMPRESSION_TIMEOUT_SECONDS, _CODEX_WS_COMPRESSION_TIMEOUT_SECONDS)


_WS_ALLOWED_ORIGINS_ENV = "HEADROOM_WS_ORIGINS"
_CORS_ALLOWED_ORIGINS_ENV = "HEADROOM_CORS_ORIGINS"
_CODEX_RESPONSES_LITE_HEADER = "x-openai-internal-codex-responses-lite"
# Memory-tool injection needs affirmative protocol evidence. A caller that
# explicitly supplies tools is handled separately at each endpoint; when the
# caller omits them, only a real client known to support Headroom's memory
# tools may opt in.
_KNOWN_TOOL_CAPABLE_CLIENTS = frozenset({"codex"})


def _client_can_receive_memory_tools(client: str | None) -> bool:
    return client in _KNOWN_TOOL_CAPABLE_CLIENTS


# Codex mirrors the responses-lite request header into the response.create
# frame body under client_metadata; upstream rejects gpt-5.x when it is
# truthy. Stripping the WS handshake header alone is insufficient
# (headroomlabs-ai/headroom#1523) — the frame-body mirror must be removed too.
_CODEX_LITE_METADATA_KEY = "ws_request_header_x_openai_internal_codex_responses_lite"


def _strip_codex_lite_metadata(raw_msg: str) -> str:
    """Remove the Codex responses-lite marker mirrored into a response.create
    frame's client_metadata. Fail-safe: returns raw_msg unchanged on any
    parse issue or when the marker is absent."""
    try:
        frame = json.loads(raw_msg)
    except (json.JSONDecodeError, TypeError, ValueError):
        return raw_msg
    if not isinstance(frame, dict):
        return raw_msg
    changed = False
    for container in (frame, frame.get("response")):
        if isinstance(container, dict):
            cm = container.get("client_metadata")
            if isinstance(cm, dict) and _CODEX_LITE_METADATA_KEY in cm:
                del cm[_CODEX_LITE_METADATA_KEY]
                changed = True
    return json.dumps(frame) if changed else raw_msg


_OPENAI_CHAT_COMPLETIONS_PATH = "/chat/completions"
_OPENAI_RESPONSES_PATH = "/responses"
_OPENAI_ORIGINAL_PATH_HEADER = "x-headroom-original-path"
_OPENAI_BASE_URL_HEADER = "x-headroom-base-url"
_decode_openai_bearer_payload = decode_openai_bearer_payload


def _normalize_openai_max_tokens(
    body: dict[str, Any], *, backend_owns_translation: bool = False
) -> None:
    """Rename the legacy ``max_tokens`` to ``max_completion_tokens`` in-place.

    This direct-OpenAI compatibility shim leaves provider-specific translation
    to backend-routed requests.

    GPT-5 / o-series chat models reject ``max_tokens`` and require
    ``max_completion_tokens``; gpt-4o/4.1 accept the latter too. So translating
    is a safe, one-way shim for current OpenAI models that lets openai-compatible
    clients (opencode, older SDKs) which still send ``max_tokens`` work unchanged.
    No-op when there is no ``max_tokens``; keeps an already-set
    ``max_completion_tokens`` and just drops the rejected legacy key.
    """
    if backend_owns_translation or not isinstance(body, dict) or "max_tokens" not in body:
        return
    legacy = body.get("max_tokens")
    if legacy is not None and body.get("max_completion_tokens") is None:
        body["max_completion_tokens"] = legacy
    body.pop("max_tokens", None)


def _apply_stream_usage_option(body: dict[str, Any]) -> None:
    """Ask the upstream for a usage chunk (for token counting) in-place, without
    overriding an explicit client ``stream_options.include_usage``.

    Forcing ``include_usage`` on a client that passed ``false`` (or that set the
    dict without the key) makes the upstream append a trailing usage-only chunk
    (``choices: []``) the client never asked for; the common
    ``chunk.choices[0].delta`` pattern then raises ``IndexError``. So only inject
    the option when the client left the choice open: no ``stream_options`` at all,
    or a ``stream_options`` dict that does not mention ``include_usage``.
    """
    stream_options = body.get("stream_options")
    if stream_options is None:
        body["stream_options"] = {"include_usage": True}
    elif isinstance(stream_options, dict) and "include_usage" not in stream_options:
        stream_options["include_usage"] = True


def _header_get(headers: dict[str, str], name: str) -> str | None:
    """Case-insensitive header lookup for plain dicts."""
    lowered = name.lower()
    for key, value in headers.items():
        if key.lower() == lowered:
            return value
    return None


#: Usage field names per OpenAI surface. Same three quantities, two spellings.
CHAT_USAGE_KEYS = {
    "input_key": "prompt_tokens",
    "output_key": "completion_tokens",
    "details_key": "prompt_tokens_details",
}
RESPONSES_USAGE_KEYS = {
    "input_key": "input_tokens",
    "output_key": "output_tokens",
    "details_key": "input_tokens_details",
}


class CCRContinuationHTTPError(Exception):
    """A CCR continuation call came back non-2xx.

    ``_retry_request`` deliberately returns rather than raises for the statuses
    it will not retry — any 4xx, an exhausted 429/529, an exhausted 5xx — so a
    continuation failure is indistinguishable from success unless the status is
    checked. Parsing such a body and returning it as the model's answer would
    serialize an upstream *error* under the original call's ``200``.

    Raising instead routes the turn into
    ``CCRResponseHandler.handle_response``'s existing continuation-failure
    path, which forwards the response it already had. That keeps one behaviour
    for every way a continuation can fail: transport error, timeout, and now
    an error status.

    Carries the status and nothing else. An upstream error body is untrusted
    content that routinely contains credential fragments, tenant identifiers
    and excerpts of the request, and the status alone identifies the failure.
    The message matters as much as any explicit log call: ``handle_response``
    logs ``repr(e)`` when a continuation raises
    (``ccr/response_handler.py:541``), so anything placed here reaches the log
    whether or not this module logs it too.
    """

    def __init__(self, status_code: int) -> None:
        super().__init__(f"CCR continuation returned HTTP {status_code}")
        self.status_code = status_code


class TurnHookUsage:
    """Upstream calls a turn hook caused that nothing else will account for.

    A hook that re-drives the model (``call_model``) makes real, billed requests.
    The handler's usage block reads exactly ONE response — the original, or
    whichever the hook returned in its place, because the handler swaps
    ``response`` for it. Every other upstream call on that turn is spend no
    surface records.

    The protocol is therefore two-sided, and both halves are required:

    * :meth:`record` every upstream response as it arrives, original included.
    * :meth:`settle` with the response the usage block will read.

    ``settle`` removes that one response's contribution, so what remains is
    exactly the delta the handler must add. Recording only the re-drives and
    adding them unconditionally — the first version of this — double-counted the
    re-drive the handler had just promoted to ``response`` and dropped the
    original entirely: one re-drive billed ``B + B`` instead of ``A + B``.

    Matching is by object identity, because the handler hands back the very
    object it recorded. A hook that synthesises a brand new response matches
    nothing and nothing is subtracted, which over-counts rather than under —
    the safe direction for a bill.
    """

    __slots__ = (
        "_seen",
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "extra_calls",
    )

    def __init__(self) -> None:
        self._seen: list[tuple[int, Any, int, int, int, int]] = []
        self.input_tokens = 0
        self.output_tokens = 0
        self.cache_read_tokens = 0
        #: Reported (Responses ``cache_write_tokens``) writes only; 0 otherwise.
        self.cache_write_tokens = 0
        self.extra_calls = 0

    def record(
        self,
        payload: Any,
        *,
        input_key: str,
        output_key: str,
        details_key: str,
    ) -> None:
        """Note one upstream response. Never raises: a hook must not be able to
        500 a request by returning an odd shape."""
        usage = payload.get("usage") if isinstance(payload, dict) else None

        if isinstance(usage, dict):
            details = usage.get(details_key)
            cached = usage_int(details.get("cached_tokens")) if isinstance(details, dict) else 0
            entry = (
                id(payload),
                payload,
                usage_int(usage.get(input_key)),
                usage_int(usage.get(output_key)),
                cached,
                _reported_cache_write(details) or 0,
            )
        else:
            entry = (id(payload), payload, 0, 0, 0, 0)
        self._seen.append(entry)

    def settle(self, final: Any) -> None:
        """Total everything except ``final``, which the usage block will read."""
        self.input_tokens = self.output_tokens = self.cache_read_tokens = 0
        self.cache_write_tokens = 0
        self.extra_calls = 0
        dropped = False
        for _ident, payload, tin, tout, cached, written in self._seen:
            if not dropped and payload is final:
                dropped = True
                continue
            self.extra_calls += 1
            self.input_tokens += tin
            self.output_tokens += tout
            self.cache_read_tokens += cached
            self.cache_write_tokens += written


def _sanitize_forwarded_response_headers(
    headers: httpx.Headers | dict[str, str],
    *extra_names: str,
) -> dict[str, str]:
    # Thin alias kept for the many call sites in this module; the policy
    # (and the list of framing headers) lives in one place so the Anthropic
    # handler strips exactly the same set — see #3019.
    return sanitize_forwarded_response_headers(headers, *extra_names)


def _replaced_json_body(response: httpx.Response, body: bytes) -> tuple[bytes, dict[str, str]]:
    """Headers for replaying ``response`` with ``body`` in place of its content.

    The upstream's validators and digests describe the original bytes;
    forwarding them would let a cache or integrity check pair them with the
    rewritten body.
    """
    headers = _sanitize_forwarded_response_headers(
        response.headers,
        "etag",
        "last-modified",
        "cache-control",
        "content-digest",
        "digest",
        "content-type",
    )
    headers["content-type"] = "application/json"
    return body, headers


def _resolve_openai_handler_path(
    request_headers: dict[str, str],
    *,
    handler_path: str,
) -> str:
    raw_path = _header_get(request_headers, _OPENAI_ORIGINAL_PATH_HEADER)
    upstream_path = raw_path.strip() if raw_path is not None else None

    default_path = f"/v1{handler_path}"
    if upstream_path is None:
        return default_path

    if not upstream_path.startswith("/") or upstream_path.startswith("//"):
        return default_path

    parsed = urlparse(upstream_path)
    if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment:
        return default_path

    if not parsed.path.endswith(handler_path):
        return f"/v1{handler_path}"

    return parsed.path


def _openai_base_url_candidate(request_headers: dict[str, str]) -> tuple[str, str] | None:
    """Return ``(raw, normalized)`` for an ``x-headroom-base-url`` override, before the guard."""
    raw_base_url = _header_get(request_headers, _OPENAI_BASE_URL_HEADER)
    if raw_base_url is None:
        return None

    normalized = _normalize_origin(raw_base_url)
    if normalized is None:
        return None

    # _normalize_origin drops the path; re-attach it so a custom upstream served
    # from a sub-path (e.g. https://host/api/v1) is preserved rather than routed
    # to the bare origin.
    path = (urlparse(raw_base_url.strip()).path or "").rstrip("/")
    if path:
        normalized = f"{normalized}{path}"

    if urlparse(normalized).scheme not in {"http", "https"}:
        return None
    return raw_base_url, normalized


def _resolve_openai_upstream_base(request_headers: dict[str, str]) -> str | None:
    candidate = _openai_base_url_candidate(request_headers)
    if candidate is None:
        return None
    raw_base_url, normalized = candidate
    if not is_safe_upstream_url(normalized):
        _reject_unsafe_openai_override(raw_base_url)
    return normalized


def _reject_unsafe_openai_override(raw_base_url: str) -> NoReturn:
    """Refuse an ``x-headroom-base-url`` that resolves to a non-public address.

    Client-supplied upstream resolves to a private/loopback/link-local or
    cloud-metadata address. Refuse, as the other routes do: falling back to
    the configured upstream would send the prompt and the Authorization
    meant for the named gateway to a host the client did not choose. Set
    HEADROOM_ALLOWED_BASE_URLS to permit specific internal endpoints.
    """
    from fastapi import HTTPException

    logger.warning("rejecting unsafe x-headroom-base-url: %r", raw_base_url)
    raise HTTPException(status_code=400, detail="Rejected unsafe upstream base URL")


async def _resolve_openai_upstream_base_async(request_headers: dict[str, str]) -> str | None:
    """:func:`_resolve_openai_upstream_base` for the async request handlers.

    The guard resolves the client-chosen host with a blocking wait; the async
    form runs that lookup on a worker thread so a slow-resolving host does not
    hold up every other request on the event loop.
    """
    candidate = _openai_base_url_candidate(request_headers)
    if candidate is None:
        return None
    raw_base_url, normalized = candidate
    if not await is_safe_upstream_url_async(normalized):
        _reject_unsafe_openai_override(raw_base_url)
    return normalized


def _upstream_pin_lapsed(url: str) -> bool:
    """True when this request pinned ``url``'s host and that pin has expired."""
    pin = guarded_pin(urlparse(url).hostname or "")
    return pin is not None and pin.is_expired()


def _websocket_proxy_for_url(url: str) -> str | None:
    """Return the system WebSocket proxy websockets would use for ``url``, if any."""
    try:
        from websockets.asyncio.client import get_proxy
        from websockets.uri import parse_uri
    except ImportError:
        return None
    try:
        return get_proxy(parse_uri(url))
    except (ValueError, TypeError):
        return None


_WEBSOCKET_PINNED_STAGGER_SECONDS = 0.25
_WEBSOCKET_PIN_RACE_FRACTION = 0.75


class _WebSocketPinExpired(RuntimeError):
    """Raised when the upstream guard pin expires before a WebSocket dial."""


class _WebSocketRaceBudgetExhausted(RuntimeError):
    """Raised when the pinned dial race budget ends before a dial starts."""


def _interleave_websocket_addresses(addresses: tuple[str, ...]) -> tuple[str, ...]:
    """Try IPv4 first, then alternate families while preserving per-family order."""
    ipv4 = [address for address in addresses if ":" not in address]
    ipv6 = [address for address in addresses if ":" in address]
    ordered: list[str] = []
    v4_iter = iter(ipv4)
    v6_iter = iter(ipv6)
    while True:
        progressed = False
        next_v4 = next(v4_iter, None)
        if next_v4 is not None:
            ordered.append(next_v4)
            progressed = True
        next_v6 = next(v6_iter, None)
        if next_v6 is not None:
            ordered.append(next_v6)
            progressed = True
        if not progressed:
            break
    return tuple(ordered)


def _websocket_no_redirect_connect(websockets_module: Any) -> type[Any] | None:
    """Return a connect class that refuses redirects for client-chosen upstreams."""
    connect = getattr(websockets_module, "connect", None)
    if isinstance(connect, type) and callable(getattr(connect, "process_redirect", None)):
        base = connect
    else:
        # websockets 13.x aliases top-level ``connect`` to the legacy connector,
        # which doesn't expose process_redirect. Use the asyncio connector
        # explicitly; 13.0 doesn't follow redirects and 13.1+ exposes the hook.
        try:
            from websockets.asyncio.client import connect as asyncio_connect
        except ImportError:
            return None
        if not isinstance(asyncio_connect, type):
            return None
        base = asyncio_connect
        if not callable(getattr(base, "process_redirect", None)):
            return base

    class _NoRedirectConnect(base):
        def process_redirect(self, exc: Exception) -> Exception:
            return exc

    return _NoRedirectConnect


def _resolve_openai_chat_handler_path(base_url: str, model: str | None) -> str:
    """Return the upstream path suffix for an OpenAI chat-completions request."""

    if is_copilot_api_url(base_url) and model_prefers_responses_api(model):
        return _OPENAI_RESPONSES_PATH
    return _OPENAI_CHAT_COMPLETIONS_PATH


def _resolve_openai_chat_forward_path(
    request_headers: dict[str, str], custom_upstream_base_url: str | None
) -> str:
    """Keep Chat Completions bodies on their effective Chat wire destination."""
    if custom_upstream_base_url is not None:
        return _resolve_openai_handler_path(
            request_headers, handler_path=_OPENAI_CHAT_COMPLETIONS_PATH
        )
    return "/v1/chat/completions"


def _append_request_query(url: str, query: str) -> str:
    if not query:
        return url
    separator = "&" if "?" in url else "?"
    return f"{url}{separator}{query}"


def _xai_hostname(url: str) -> str | None:
    """Return ``url``'s hostname with any fully-qualified trailing dot removed.

    ``https://api.x.ai.`` resolves to the same host as ``https://api.x.ai`` but
    ``urlparse`` reports a distinct hostname, so a client-supplied
    ``x-headroom-base-url`` could otherwise slip past the comparison below.
    """
    hostname = urlparse(url).hostname
    return hostname.rstrip(".") if hostname else hostname


def _is_xai_upstream(upstream_base_url: str) -> bool:
    """Return whether the selected upstream is the official xAI API host.

    Compares the parsed hostname only: a path, scheme or port variation of
    ``api.x.ai`` is still xAI and must not receive OpenAI-side credentials.
    """
    return _xai_hostname(upstream_base_url) == _xai_hostname(XAI_API_URL)


def _normalize_origin(origin: str) -> str | None:
    try:
        parsed = urlparse(origin.strip())
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return None
    if not parsed.scheme or not hostname:
        return None
    scheme = parsed.scheme.lower()
    hostname = hostname.lower()
    if scheme not in {"http", "https", "ws", "wss"}:
        return None
    default_port = (scheme in {"http", "ws"} and port == 80) or (
        scheme in {"https", "wss"} and port == 443
    )
    host_part = f"[{hostname}]" if ":" in hostname else hostname
    port_part = "" if port is None or default_port else f":{port}"
    return f"{scheme}://{host_part}{port_part}"


def _allowed_ws_origins_from_env() -> list[str] | None:
    raw = os.environ.get(_WS_ALLOWED_ORIGINS_ENV)
    if raw is None or not raw.strip():
        raw = os.environ.get(_CORS_ALLOWED_ORIGINS_ENV)
    if raw is None or not raw.strip():
        return None
    # "*" is a CORS answer (which pages may read a response). It never waives
    # the Origin check, which decides whether the proxy acts on the request at
    # all, so it is dropped here; a list left empty means the loopback default.
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return [origin for origin in origins if origin != "*"] or None


def _origin_matches_env_allowlist(origin: str, allowed_origins: list[str]) -> bool:
    normalized_origin = _normalize_origin(origin)
    if normalized_origin is None:
        return False
    normalized_allowed = {
        normalized
        for allowed in allowed_origins
        for normalized in (_normalize_origin(allowed),)
        if normalized is not None
    }
    return normalized_origin in normalized_allowed


def _is_loopback_ws_origin(origin: str) -> bool:
    try:
        parsed = urlparse(origin.strip())
        hostname = parsed.hostname
    except ValueError:
        return False
    if parsed.scheme.lower() not in {"http", "https", "ws", "wss"}:
        return False
    if hostname is None:
        return False
    return is_loopback_host(hostname)


def _is_allowed_websocket_origin(headers: dict[str, str], *, request_scheme: str = "http") -> bool:
    """Return True when the WebSocket Origin matches the configured policy.

    Native clients commonly omit Origin, so absence is allowed. An explicit
    origin configured via HEADROOM_WS_ORIGINS or HEADROOM_CORS_ORIGINS is a
    full-origin grant, independent of the destination scheme. Otherwise the
    origin must be a loopback origin whose effective scheme (``ws``/``wss``
    mapped to ``http``/``https``) matches the request's effective scheme and
    whose authority matches the request's own Host origin. A ``*`` entry
    matches nothing.
    """
    origin = _header_get(headers, "origin")
    if not origin:
        return True

    allowed_origins = _allowed_ws_origins_from_env()
    if allowed_origins is not None:
        return _origin_matches_env_allowlist(origin, allowed_origins)

    effective_scheme = normalize_http_scheme(request_scheme)
    if not effective_scheme or origin_http_scheme(origin) != effective_scheme:
        return False
    if not _is_loopback_ws_origin(origin):
        return False
    host_header = _header_get(headers, "host")
    if not host_header:
        return False
    normalized_origin = _normalize_origin(origin)
    host_origin = _normalize_origin(f"{effective_scheme}://{host_header.strip()}")
    if normalized_origin is None or host_origin is None:
        return False
    _, _, origin_rest = normalized_origin.partition("://")
    return f"{effective_scheme}://{origin_rest}" == host_origin


def _passthrough_usage_from_json(payload: Any, provider: str | None = None) -> dict[str, int]:
    """Normalize usage from pass-through provider response shapes."""
    if not isinstance(payload, dict):
        return {}

    usage_meta = payload.get("usageMetadata")
    if isinstance(usage_meta, dict):
        return {
            "input_tokens": usage_int(usage_meta.get("promptTokenCount")),
            "output_tokens": gemini_output_tokens(usage_meta),
            "cache_read_input_tokens": usage_int(usage_meta.get("cachedContentTokenCount")),
        }

    usage = payload.get("usage")
    if isinstance(usage, dict):
        input_tokens = usage.get("input_tokens")
        if input_tokens is None:
            input_tokens = usage.get("prompt_tokens")
        output_tokens = usage.get("output_tokens")
        if output_tokens is None:
            output_tokens = usage.get("completion_tokens")
        details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
        cache_read = details.get("cached_tokens") if isinstance(details, dict) else None
        cache_5m, cache_1h = anthropic_cache_ttl_buckets(usage)
        return {
            # The billed total. Anthropic-shape usage reports input_tokens as
            # the uncached tail only (cache buckets are disjoint); OpenAI's
            # headline figure is already inclusive. Callers derive uncached as
            # total - read - write, which is only right on the total.
            "input_tokens": billed_input_from_usage(usage, provider) or usage_int(input_tokens),
            "output_tokens": usage_int(output_tokens),
            "cache_read_input_tokens": usage_int(usage.get("cache_read_input_tokens", cache_read)),
            # Responses spells a billed write ``input_tokens_details.cache_write_tokens``.
            "cache_creation_input_tokens": usage_int(
                usage.get(
                    "cache_creation_input_tokens",
                    details.get("cache_write_tokens") if isinstance(details, dict) else None,
                )
            ),
            "cache_creation_ephemeral_5m_input_tokens": cache_5m,
            "cache_creation_ephemeral_1h_input_tokens": cache_1h,
        }

    return {}


def _passthrough_model_from_path(path: str, endpoint_name: str) -> str:
    marker = "/models/"
    if marker in path:
        model_part = path.split(marker, 1)[1].split("/", 1)[0]
        model = model_part.split(":", 1)[0]
        if model:
            return model
    return f"passthrough:{endpoint_name}"


def _openai_responses_unit_parallelism() -> int:
    raw = os.getenv(_OPENAI_RESPONSES_UNIT_PARALLELISM_ENV)
    if raw is None or raw.strip() == "":
        return _OPENAI_RESPONSES_UNIT_PARALLELISM_DEFAULT
    try:
        requested = int(raw)
    except ValueError:
        logger.warning(
            "Invalid %s=%r; using default %d",
            _OPENAI_RESPONSES_UNIT_PARALLELISM_ENV,
            raw,
            _OPENAI_RESPONSES_UNIT_PARALLELISM_DEFAULT,
        )
        return _OPENAI_RESPONSES_UNIT_PARALLELISM_DEFAULT
    return max(1, min(_OPENAI_RESPONSES_UNIT_PARALLELISM_MAX, requested))


def _openai_responses_deadline_started_at(timeout: float) -> float | None:
    """Deadline origin shared by every compress call of one Responses request.

    A Responses request fans out over many ``ContentRouter.compress`` calls,
    and Kompress starts a fresh ``HEADROOM_COMPRESSION_DEADLINE_MS`` clock in
    each one unless it is handed an origin. Without one, a request past its
    ``timeout`` keeps running inference long after the awaiter gave up, and
    that timeout debt quarantines compression for every request behind it.
    Stamped before the job is queued, because ``timeout`` counts queue wait
    too. ``None`` when the deadline is disabled (``0``).

    The budget is also capped at 75% of ``timeout``: the deadline only stops
    the NEXT Kompress chunk, so the chunk already running when it expires, the
    splice and the output serialization need the rest. Kompress checks
    ``now - origin > deadline``, so a shorter budget is a backdated origin.
    """
    from headroom.transforms.content_router import _compression_deadline_seconds

    deadline_s = _compression_deadline_seconds()
    if deadline_s <= 0:
        return None
    budget_s = min(deadline_s, 0.75 * timeout)
    return time.perf_counter() - (deadline_s - budget_s)


def _openai_responses_unit_executor() -> ThreadPoolExecutor:
    global _OPENAI_RESPONSES_UNIT_EXECUTOR
    with _OPENAI_RESPONSES_UNIT_EXECUTOR_LOCK:
        if _OPENAI_RESPONSES_UNIT_EXECUTOR is None:
            _OPENAI_RESPONSES_UNIT_EXECUTOR = ThreadPoolExecutor(
                max_workers=_OPENAI_RESPONSES_UNIT_PARALLELISM_MAX,
                thread_name_prefix="headroom-openai-unit",
            )
        return _OPENAI_RESPONSES_UNIT_EXECUTOR


def _openai_responses_unit_cache_key(
    unit: Any,
    *,
    model: str,
    target_ratio: float | None = None,
) -> str:
    text_hash = hashlib.sha256(unit.text.encode("utf-8", errors="replace")).hexdigest()
    key_payload = {
        "version": _OPENAI_RESPONSES_UNIT_CACHE_VERSION,
        "model": model,
        "provider": unit.provider,
        "endpoint": unit.endpoint,
        "role": unit.role,
        "item_type": unit.item_type,
        "cache_zone": unit.cache_zone,
        "mutable": unit.mutable,
        "min_bytes": unit.min_bytes,
        "context": unit.context,
        "question": unit.question,
        "bias": unit.bias,
        "metadata": unit.metadata,
        "target_ratio": target_ratio,
        "text_sha256": text_hash,
    }
    serialized = json.dumps(key_payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _openai_responses_result_with_cache_hit(result: Any) -> Any:
    router_result = getattr(result, "router_result", None)
    if router_result is None:
        return result
    return replace(result, router_result=replace(router_result, cache_hit=True))


def _openai_responses_cached_ccr_markers_live(result: Any) -> bool:
    """Return whether CCR markers generated for a cached unit are still retrievable.

    The unit-result cache outlives CCR entries: it has no TTL, while a CCR entry
    expires after the CCR TTL and is written only when the unit is compressed.
    Treat an expired generated entry as a miss so compression stores it again.
    Inherited markers cannot be restored by recompressing the unit. A store that
    cannot be consulted keeps the previous behaviour (reuse).
    """
    compressed = getattr(result, "compressed", None)
    if not isinstance(compressed, str):
        return True
    hashes = Counter(match.group(1).lower() for match in _CCR_HASH_RE.finditer(compressed))
    original = getattr(result, "original", "")
    if isinstance(original, str):
        # Inherited markers are preserved byte-for-byte; extra occurrences are generated.
        hashes -= Counter(match.group(1).lower() for match in _CCR_HASH_RE.finditer(original))
    if not hashes:
        return True
    try:
        from headroom.cache.compression_store import get_compression_store

        store = get_compression_store()
        return all(store.exists(hash_key) for hash_key in hashes)
    except Exception:
        logger.debug("CCR liveness check for a cached Responses unit failed")
        return True


def _codex_ws_text_shape(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return "empty"
    if stripped.startswith("```"):
        return "code_fence"
    if stripped.startswith("<") and stripped.endswith(">"):
        return "xml_or_html"
    if stripped.startswith("["):
        return "json_array_like"
    if stripped.startswith("{"):
        lines = [line for line in stripped.splitlines() if line.strip()]
        if len(lines) > 1 and all(line.lstrip().startswith("{") for line in lines[:20]):
            return "jsonl_like"
        return "json_object_like"
    if stripped.startswith("Traceback (most recent call last)"):
        return "traceback"
    lines = stripped.splitlines()
    sample = lines[:50]
    if sample:
        timestamp_lines = sum(
            1
            for line in sample
            if len(line) >= 10 and line[:4].isdigit() and line[4:5] == "-" and line[7:8] == "-"
        )
        level_lines = sum(
            1
            for line in sample
            if any(level in line for level in (" ERROR ", " WARN ", " WARNING ", " INFO "))
        )
        search_lines = sum(
            1
            for line in sample
            if ":" in line and line.split(":", 2)[1:2] and line.split(":", 2)[1].isdigit()
        )
        if timestamp_lines >= max(2, len(sample) // 5) or level_lines >= max(2, len(sample) // 5):
            return "log_like"
        if search_lines >= max(2, len(sample) // 3):
            return "search_result_like"
    return "plain_text_like"


def _json_debug_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))


def _log_codex_compression_debug(_event: str, **_payload: Any) -> None:
    return


_CODEX_COMPRESSION_DEBUG_NOOP = _log_codex_compression_debug


def _codex_compression_debug_enabled() -> bool:
    return _log_codex_compression_debug is not _CODEX_COMPRESSION_DEBUG_NOOP


_OPENAI_TOOL_SCHEMA_DROP_KEYS = {
    "$id",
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
# Kept for backward compatibility with evals that import this symbol.
# The canonical set lives in headroom.proxy.tool_schema_compaction.


def _json_byte_len(value: Any) -> int:
    return len(_json_debug_dumps(value).encode("utf-8", errors="replace"))


def _shape_openai_responses_payload(
    payload: dict[str, Any],
    *,
    model: str,
    request_id: str,
    output_shaper_enabled: bool | None = None,
    conversation_key: str | None = None,
) -> tuple[list[str], bool]:
    """Output shaping for a Responses payload (opt-in, HEADROOM_OUTPUT_SHAPER).

    The Responses counterpart of the Anthropic handler's shaping block:
    conversation-stable holdout assignment, stratum labelling for the
    output-savings ledger, then verbosity steering on the ``instructions``
    tail.

    Returns ``(labels, mutated)``. ``labels`` are carried on the transforms
    channel for both arms (the control arm's stratum label is what feeds the
    ledger's live baseline); ``mutated`` is True only when the payload bytes
    actually changed, so an unshaped control-arm request never forces a
    re-serialization of byte-faithful client bytes. Never raises — shaping
    must not be able to break request forwarding.
    """
    try:
        from headroom.proxy.output_savings import (
            assign_arm,
            conversation_key_from_responses_body,
            conversation_label,
            stratum_key,
            stratum_label,
        )
        from headroom.proxy.output_shaper import (
            OutputShaperSettings,
            classify_responses_turn,
            output_holdout_fraction,
            resolve_verbosity_level,
            shape_responses_request,
        )

        settings = OutputShaperSettings.from_env(enabled=output_shaper_enabled)
        if not settings.enabled:
            return [], False

        holdout = output_holdout_fraction()
        # A caller that shapes the same request twice passes one key, so both
        # passes land in the same arm.
        conversation = conversation_key or conversation_key_from_responses_body(payload)
        arm = assign_arm(conversation, holdout)

        turn_kind = classify_responses_turn(payload.get("input")).value
        approx_input_tokens = len(json.dumps(payload)) // 4
        stratum = stratum_key(
            turn_kind=turn_kind,
            input_tokens=approx_input_tokens,
            model=model or str(payload.get("model", "")),
            has_tools=bool(payload.get("tools")),
        )
        # The conversation is the unit the arm was assigned to, so the ledger
        # needs it to count distinct conversations rather than requests.
        labels = [stratum_label(arm, stratum), conversation_label(conversation)]

        if arm != "treatment":
            return labels, False

        level, src = resolve_verbosity_level(settings)
        shape_result = shape_responses_request(payload, settings, level_override=level)
        if shape_result.changed:
            labels.extend(shape_result.labels or [])
            logger.info(
                "[%s] OutputShaper(responses, L%s/%s): %s",
                request_id,
                level,
                src,
                shape_result.labels,
            )
        return labels, shape_result.changed
    except Exception:  # pragma: no cover - defensive; never break forwarding
        logger.warning("[%s] OutputShaper(responses) failed; skipping", request_id, exc_info=True)
        return [], False


def _compact_openai_responses_tools(
    payload: dict[str, Any],
) -> tuple[dict[str, Any], bool, int, int]:
    from headroom.proxy.tool_schema_compaction import compact_tools

    return compact_tools(payload)


def _codex_additional_tools_lift_enabled() -> bool:
    from headroom.proxy import runtime_env

    return (
        runtime_env.getenv("HEADROOM_CODEX_ADDITIONAL_TOOLS_LIFT", "1") or "1"
    ).strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _lift_codex_additional_tools(
    payload: dict[str, Any],
    *,
    request_id: str | None = None,
    restore_plan: list[dict[str, Any]] | None = None,
) -> int:
    """Lift Codex ``additional_tools`` input items into top-level ``tools``.

    Codex CLI 0.149.0 stopped sending a top-level ``tools`` array on
    ``/v1/responses`` for models its capability cache flags (``gpt-5.6-sol``,
    its current default): tool definitions ride inside ``input`` as items of
    type ``additional_tools``. Every tools consumer downstream -- schema
    compaction, the output-shaper stratum, tools token accounting -- reads
    only ``payload["tools"]``, so those requests classified "notools" and
    recorded zero tool-schema savings while forwarding normally (#3185).

    Mutates *payload* in place: concatenates the items' ``tools`` arrays into
    ``payload["tools"]`` and drops the carrier items from ``input``. Returns
    the number of lifted tool definitions (0 = no-op).

    This is an *internal* normalization only. The forwarded payload must keep
    the shape the client sent, so callers pass ``restore_plan`` and hand it to
    :func:`_restore_codex_additional_tools` before forwarding -- forwarding the
    lifted shape costs a stateful session its whole tool surface (the 0.36.3
    regression from #3186). No-op when the payload
    already carries top-level tools, so classic-encoding clients are
    untouched and a future Codex reverting the change costs nothing. The
    classic top-level encoding is accepted upstream for these models --
    Codex <= 0.148 still sends it for ``gpt-5.6-sol`` -- verified against the
    live ChatGPT Codex backend with executed tool calls. Disable with
    ``HEADROOM_CODEX_ADDITIONAL_TOOLS_LIFT=0``.
    """
    if not isinstance(payload, dict) or payload.get("tools"):
        return 0
    items = payload.get("input")
    if not isinstance(items, list):
        return 0
    if not any(isinstance(item, dict) and item.get("type") == "additional_tools" for item in items):
        return 0
    if not _codex_additional_tools_lift_enabled():
        return 0
    lifted: list[Any] = []
    kept: list[Any] = []
    plan: list[dict[str, Any]] = []
    for item in items:
        if (
            isinstance(item, dict)
            and item.get("type") == "additional_tools"
            and isinstance(item.get("tools"), list)
            and item["tools"]
        ):
            # `kept_index` is the carrier's position among the items that
            # survive the lift, so the restore re-inserts it in the same
            # relative slot even when compression rewrites the transcript.
            plan.append(
                {
                    "kept_index": len(kept),
                    "item": {k: v for k, v in item.items() if k != "tools"},
                    "tools": list(item["tools"]),
                }
            )
            lifted.extend(item["tools"])
        else:
            kept.append(item)
    if not lifted:
        return 0
    payload["tools"] = lifted
    payload["input"] = kept
    if restore_plan is not None:
        restore_plan.extend(plan)
    logger.info(
        "[%s] Lifted %d Codex additional_tools definitions to top-level tools",
        request_id or "-",
        len(lifted),
    )
    return len(lifted)


def _restore_codex_additional_tools(
    payload: dict[str, Any],
    restore_plan: list[dict[str, Any]],
    *,
    request_id: str | None = None,
) -> int:
    """Undo :func:`_lift_codex_additional_tools`, keeping compaction's work.

    The lift exists so Headroom's tools consumers engage; it must not change
    what Codex sees on the wire. ``tools`` is a per-request parameter, while
    ``additional_tools`` is an ``input`` item and therefore part of the
    conversation transcript. A stateful session (Codex TUI/app-server over
    WebSocket) declares its tools once and relies on the transcript for every
    later turn, so forwarding the lifted shape leaves that transcript
    tool-less: turn one works, then shell/filesystem access vanishes for the
    rest of the session -- the 0.36.3 regression from #3186. Stateless HTTP
    hid it in review: every request re-sends the carrier, so the lift refires
    each turn and nothing is ever lost.

    Rewrites *payload* in place -- moves ``payload["tools"]`` (post-compaction)
    back into ``additional_tools`` carriers at their original positions and
    drops the top-level array. Returns the number of definitions restored.
    """
    if not isinstance(payload, dict) or not restore_plan:
        return 0
    items = payload.get("input")
    if not isinstance(items, list):
        return 0
    if any(
        isinstance(item, dict) and item.get("type") == "additional_tools" and item.get("tools")
        for item in items
    ):
        # Already in carrier form -- restoring again would duplicate the
        # definitions. Keeps the restore idempotent.
        return 0
    tools = payload.get("tools")
    if not isinstance(tools, list):
        tools = []

    original_total = sum(len(entry.get("tools") or []) for entry in restore_plan)
    if not tools:
        # A consumer emptied the array. Restoring the definitions as Codex
        # sent them is strictly safer than forwarding a tool-less payload.
        slices = [list(entry.get("tools") or []) for entry in restore_plan]
    elif len(tools) == original_total:
        slices = []
        offset = 0
        for entry in restore_plan:
            width = len(entry.get("tools") or [])
            slices.append(tools[offset : offset + width])
            offset += width
    else:
        # The definition count changed (deferral, injection), so the original
        # per-carrier split no longer maps. The whole set rides the first
        # carrier rather than being distributed on a stale boundary.
        slices = [list(tools)] + [[] for _ in restore_plan[1:]]

    restored_items = list(items)
    restored = 0
    shift = 0
    for entry, tool_slice in zip(restore_plan, slices):
        if not tool_slice:
            continue
        carrier = dict(entry.get("item") or {})
        carrier["type"] = "additional_tools"
        carrier["tools"] = tool_slice
        position = entry.get("kept_index")
        if not isinstance(position, int) or position < 0:
            position = len(restored_items)
        restored_items.insert(min(position + shift, len(restored_items)), carrier)
        shift += 1
        restored += len(tool_slice)

    if not restored:
        return 0
    payload["input"] = restored_items
    payload.pop("tools", None)
    logger.debug(
        "[%s] Restored %d Codex tool definitions to additional_tools",
        request_id or "-",
        restored,
    )
    return restored


def _allow_responses_memory_tools(is_chatgpt_auth: bool) -> bool:
    # Preserve the ChatGPT Codex route's existing store policy and memory-tool
    # exclusion while API Responses memory continuations stay stateless.
    return not is_chatgpt_auth


def _ensure_chatgpt_responses_store_false(
    payload: dict[str, Any],
    *,
    is_chatgpt_auth: bool,
) -> bool:
    """Return True when ChatGPT auth requires and receives a store rewrite."""

    if is_chatgpt_auth and payload.get("store") is not False:
        payload["store"] = False
        return True
    return False


def _web_search_history_drop_enabled() -> bool:
    from headroom.proxy import runtime_env

    return (runtime_env.getenv("HEADROOM_WEB_SEARCH_HISTORY", "1") or "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _drop_undeclared_web_search_calls(
    payload: dict[str, Any],
    *,
    request_id: str | None = None,
) -> int:
    """Drop hosted ``web_search_call`` items from a request that cannot search.

    Workaround for an OpenAI backend behaviour, not a Headroom bug. Codex on a
    custom model provider (how Headroom wraps it) compacts locally: it resends
    the whole history to ``/v1/responses`` with ``tools: []``. When that
    history holds a hosted ``web_search_call`` item, the ChatGPT backend
    answers 200 and then the in-band error "response protection is
    unavailable". Codex ignores in-band ``error`` events, reports "stream
    closed before response.completed", retries, and runs the same compaction
    before every later prompt, so the session never answers again. The same
    body completes with the ``web_search_call`` items removed, or with a
    web_search tool declared.

    Only the search action (its query or URL) leaves the history; the results
    were never in it, and the model's answer that followed is a separate
    ``message`` item that stays. A tool counts as declared in top-level
    ``tools`` or in a Codex ``additional_tools`` input item (Codex >= 0.149
    sends tools that way), under any ``web_search*`` type spelling. A request
    continuing ``previous_response_id`` is left alone: its declarations may
    live server-side.

    Mutates *payload* in place and returns the number of items dropped
    (0 = untouched). Callers skip it for a bypass request
    (``x-headroom-bypass: true``), which asked for its bytes untouched.
    Disable with ``HEADROOM_WEB_SEARCH_HISTORY=0`` (a registered runtime-env
    knob, so ``headroom wrap`` also pushes it to a reused proxy). Remove once
    the backend accepts such a body.
    """
    items = payload.get("input")
    if not isinstance(items, list) or payload.get("previous_response_id"):
        return 0
    if not any(isinstance(item, dict) and item.get("type") == "web_search_call" for item in items):
        return 0
    tools = payload.get("tools")
    declared = list(tools) if isinstance(tools, list) else []
    for item in items:
        if isinstance(item, dict) and item.get("type") == "additional_tools":
            declared.extend(item["tools"] if isinstance(item.get("tools"), list) else [])
    if any(
        isinstance(tool, dict) and str(tool.get("type") or "").startswith("web_search")
        for tool in declared
    ):
        return 0
    if not _web_search_history_drop_enabled():
        return 0
    kept = [
        item
        for item in items
        if not (isinstance(item, dict) and item.get("type") == "web_search_call")
    ]
    payload["input"] = kept
    dropped = len(items) - len(kept)
    logger.info(
        "event=web_search_history request_id=%s dropped=%d reason=no_web_search_tool",
        request_id or "-",
        dropped,
    )
    return dropped


def _drop_undeclared_web_search_calls_from_frame(
    raw_msg: str,
    *,
    request_id: str | None = None,
) -> str:
    """Apply :func:`_drop_undeclared_web_search_calls` to a WS ``response.create`` frame.

    Returns *raw_msg* unchanged (same object) unless items were dropped. The
    substring prescreen keeps every frame without a ``web_search_call`` from
    paying a parse. JSON can spell the type with ``\\uXXXX`` escapes
    (``"web_search\\u005fcall"``), and a letter or underscore can only be
    escaped that way, so a frame holding any ``\\u`` is parsed too.
    """
    if '"web_search_call"' not in raw_msg and "\\u" not in raw_msg:
        return raw_msg
    try:
        frame = json.loads(raw_msg)
    except (json.JSONDecodeError, TypeError, ValueError):
        return raw_msg
    if not isinstance(frame, dict) or frame.get("type") != "response.create":
        return raw_msg
    payload = frame["response"] if isinstance(frame.get("response"), dict) else frame
    if not _drop_undeclared_web_search_calls(payload, request_id=request_id):
        return raw_msg
    return json.dumps(frame)


_RESPONSES_OUTPUT_ITEM_TYPES = frozenset(
    {
        "custom_tool_call_output",
        "function_call_output",
        "local_shell_call_output",
        "apply_patch_call_output",
    }
)


def _responses_part_text(value: Any) -> str:
    """Best-effort text from a Responses item field (string or part list)."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        texts = []
        for part in value:
            if isinstance(part, str):
                texts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                texts.append(part["text"])
        return "\n".join(t for t in texts if t)
    return ""


def _responses_input_to_waste_messages(instructions: Any, input_data: Any) -> list[dict[str, Any]]:
    """Convert a Responses payload to OpenAI-style messages for waste parsing (#820).

    Telemetry-only — never used as a compression input. Tool output items
    become ``role="tool"`` messages so tool results (where most waste lives)
    reach ``parse_messages``; ``message`` items keep their role and joined
    part text.
    """
    messages: list[dict[str, Any]] = []
    if isinstance(instructions, str) and instructions:
        messages.append({"role": "system", "content": instructions})
    if isinstance(input_data, str):
        if input_data:
            messages.append({"role": "user", "content": input_data})
        return messages
    if not isinstance(input_data, list):
        return messages
    for item in input_data:
        if not isinstance(item, dict):
            continue
        if item.get("type") in _RESPONSES_OUTPUT_ITEM_TYPES:
            text = _responses_part_text(item.get("output"))
            if text:
                message: dict[str, Any] = {"role": "tool", "content": text}
                call_id = item.get("call_id")
                if isinstance(call_id, str) and call_id:
                    message["tool_call_id"] = call_id
                messages.append(message)
            continue
        text = _responses_part_text(item.get("content"))
        if text:
            role = item.get("role")
            messages.append(
                {"role": role if isinstance(role, str) and role else "user", "content": text}
            )
    return messages


def _responses_input_to_learner_messages(
    instructions: Any,
    input_data: Any,
) -> list[dict[str, Any]]:
    """Normalize Responses input for ``TrafficLearner``.

    The learner already understands Anthropic-style ``tool_use`` / ``tool_result``
    blocks. Converting at the provider boundary keeps that extraction logic shared
    without teaching the learner about every OpenAI transport shape.
    """
    messages: list[dict[str, Any]] = []
    if isinstance(instructions, str) and instructions:
        messages.append({"role": "system", "content": instructions})
    if isinstance(input_data, str):
        if input_data:
            messages.append({"role": "user", "content": input_data})
        return messages
    if not isinstance(input_data, list):
        return messages

    for item in input_data:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type == "function_call":
            arguments = item.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    parsed_arguments = json.loads(arguments)
                except (json.JSONDecodeError, TypeError):
                    parsed_arguments = {}
                arguments = parsed_arguments if isinstance(parsed_arguments, dict) else {}
            if not isinstance(arguments, dict):
                arguments = {}
            messages.append(
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": item.get("call_id", ""),
                            "name": item.get("name", "unknown"),
                            "input": arguments,
                        }
                    ],
                }
            )
            continue
        if item_type in _RESPONSES_OUTPUT_ITEM_TYPES:
            output = item.get("output", "")
            output_text = _responses_part_text(output)
            if not output_text and output not in (None, ""):
                output_text = json.dumps(output, ensure_ascii=False, default=str)
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": item.get("call_id", ""),
                            "content": output_text,
                            "is_error": bool(item.get("is_error"))
                            or item.get("status") in {"failed", "error", "incomplete"},
                        }
                    ],
                }
            )
            continue
        text = _responses_part_text(item.get("content"))
        if text:
            role = item.get("role")
            messages.append(
                {"role": role if isinstance(role, str) and role else "unknown", "content": text}
            )
    return messages


def _should_buffer_openai_responses_stream_ccr(
    *,
    stream: bool,
    ccr_response_handler_enabled: bool,
    tools: Any,
    is_chatgpt_auth: bool,
    upstream_base_url: str | None = None,
) -> bool:
    """Return whether streaming Responses CCR should use buffered JSON mode.

    OpenCode Zen validates OpenCode-client attribution on the wire and rejects
    requests Headroom has reshaped (``stream:false`` plus
    ``accept: application/json``) with ``403 FreeTierError`` (#3656). Leave the
    client's streaming request untouched for that gateway.
    """

    return bool(
        stream
        and ccr_response_handler_enabled
        and not is_chatgpt_auth
        and not is_opencode_zen_base(upstream_base_url)
        and has_ccr_retrieve_tool(tools)
    )


def _should_inject_openai_chat_ccr_tool(
    *, ccr_inject_tool: bool, stream: bool, stream_eligible: bool = False
) -> bool:
    """Return whether chat-completions can redeem an injected CCR tool.

    The non-streaming path intercepts a ``headroom_retrieve`` call and resolves
    it. A streaming turn can only when ``stream_eligible``
    (:func:`_can_serve_openai_chat_stream_retrieval`): the call is then withheld
    from the client and answered in a continuation round. Elsewhere the client
    would see a call to a tool it never declared.
    """
    return bool(ccr_inject_tool and (stream_eligible or not stream))


def _can_serve_openai_chat_stream_retrieval(
    *,
    body: dict[str, Any],
    ccr_response_handler_enabled: bool,
    ccr_inject_tool: bool,
    routed_to_backend: bool,
) -> bool:
    """Return whether a streaming chat turn can answer ``headroom_retrieve`` itself.

    Requiring a non-empty client ``tools`` array keeps the rule from #3810: a
    request with no tools is not an agent harness and must not be handed a tools
    array it never sent. A backend route streams through its own path, with no
    continuation loop, and ``n > 1`` streams several answers a continuation
    round cannot extend.
    """
    n = body.get("n")
    return bool(
        body.get("stream")
        and ccr_response_handler_enabled
        and ccr_inject_tool
        and body.get("tools")
        and isinstance(body["tools"], list)
        and not routed_to_backend
        and not (isinstance(n, int) and n > 1)
    )


def _responses_result_without_unredeemable_markers(
    result: tuple[Any, ...], client_input: list[Any], *, request_id: str
) -> tuple[Any, ...]:
    """A Responses compression result with marker-carrying input items restored.

    The tokens saved it reports shrink by the share of the cut that was undone,
    so savings are booked only for what went out shortened.
    """
    compressed, _, saved, _, _, bytes_before, bytes_after, *_ = result
    sent = compressed.get("input") if isinstance(compressed, dict) else None
    if not isinstance(sent, list):
        return result
    restored = restore_unredeemable_markers(
        sent, client_input, endpoint="/v1/responses", request_id=request_id
    )
    if restored is sent:
        return result
    compressed = {**compressed, "input": restored}
    new_after = len(json.dumps(compressed).encode("utf-8"))
    cut = bytes_before - bytes_after
    kept_share = max(0.0, (bytes_before - new_after) / cut) if cut > 0 else 0.0
    return (
        compressed,
        result[1],
        int(saved * min(kept_share, 1.0)),
        *result[3:6],
        new_after,
        *result[7:],
    )


def _is_openai_chat_stream_ccr_eligible(
    *,
    body: dict[str, Any],
    enabled: bool,
    ccr_response_handler_enabled: bool,
    ccr_inject_tool: bool,
    routed_to_backend: bool,
    upstream_base_url: str | None = None,
) -> bool:
    """Return whether a streaming chat turn may answer retrievals by buffering.

    Opt-in (``enabled``); by default such a turn keeps streaming and the
    retrieval is answered in-stream. On top of
    :func:`_can_serve_openai_chat_stream_retrieval`, buffering cannot serve:

    - ``logprobs``, which resynthesis does not carry.
    - OpenCode Zen, which rejects requests Headroom has reshaped
      (``stream:false`` plus ``accept: application/json``) with
      ``403 FreeTierError`` (#3656).
    """
    return bool(
        enabled
        and _can_serve_openai_chat_stream_retrieval(
            body=body,
            ccr_response_handler_enabled=ccr_response_handler_enabled,
            ccr_inject_tool=ccr_inject_tool,
            routed_to_backend=routed_to_backend,
        )
        and not body.get("logprobs")
        and not is_opencode_zen_base(upstream_base_url)
    )


def _chat_body_has_ccr_marker(body: dict[str, Any]) -> bool:
    """Is there anything in the outgoing messages a resident tool could be called for?

    Goes by marker shape alone, without the ownership check that decides
    injection (#2836). An expired hash can still draw a retrieval call once the
    tool is resident, and only the continuation loop can answer that call.
    """
    messages = body.get("messages")
    return isinstance(messages, list) and body_carries_ccr_marker(messages)


def _take_stream_options_for_buffered_chat(body: dict[str, Any]) -> bool:
    """Drop ``stream_options`` from a body going out as ``stream: false``.

    OpenAI answers 400 to ``stream_options`` on a non-streaming request. Returns
    whether the client should still get the usage chunk, decided by the same
    rule a plain streamed turn uses so the two cannot drift apart.
    """
    _apply_stream_usage_option(body)
    stream_options = body.pop("stream_options", None)
    return isinstance(stream_options, dict) and bool(stream_options.get("include_usage"))


def _buffered_chat_reply_as_sse(
    result: Response,
    *,
    ccr_response_handler: Any,
    include_usage: bool,
    continuation_status: int | None,
    request_id: str,
) -> Response:
    """Turn the direct chat path's JSON reply into what a streaming client reads.

    Anything but a 200 goes back untouched. Inside the grace window that hands
    the client the real status, and past it :func:`buffered_ccr_asgi_call` turns
    it into a typed stream error (#2997, #3079).
    """
    from fastapi.responses import JSONResponse, StreamingResponse

    from headroom.ccr.response_handler import RESIDUAL_CCR_ERROR, StreamingCCRHandler

    if result.status_code != 200:
        return result

    try:
        reply = json.loads(result.body)
    except (TypeError, ValueError):
        reply = None
    choices = reply.get("choices") if isinstance(reply, dict) else None
    first_choice = choices[0] if isinstance(choices, list) and choices else None
    if not isinstance(first_choice, dict) or not isinstance(first_choice.get("message"), dict):
        logger.warning(f"[{request_id}] CCR: rejecting malformed buffered chat 200 reply")
        return JSONResponse(
            status_code=502,
            content={
                "error": {
                    "type": "upstream_protocol_error",
                    "message": "Upstream returned an invalid buffered response.",
                }
            },
        )

    sse_headers = {
        k: v
        for k, v in result.headers.items()
        if k.lower() not in ("content-length", "content-type")
    }

    # A retrieval call standing alone means the continuation failed, and the
    # client cannot act on a tool it never declared. Next to a client tool it is
    # the turn handle_response gives back when a continuation fails, because the
    # model made no newer decision, so that goes to the client as is. A plain JSON
    # error works on both sides of the commit: the wrapper turns it into a typed
    # stream error if SSE is already on the wire, so a rate limit on the
    # continuation still reads as a rate limit.
    if ccr_response_handler.residual_ccr_status(reply, "openai") == RESIDUAL_CCR_ERROR:
        status = continuation_status or 502
        logger.warning(
            f"[{request_id}] CCR: buffered chat reply still contains headroom_retrieve "
            f"after handling; failing closed with {status}"
        )
        return JSONResponse(
            status_code=status,
            headers=sse_headers,
            content={
                "error": {
                    "message": "Unable to safely complete streamed CCR retrieval.",
                    "type": OPENAI_ERROR_FORMAT.error_type_for_status(status),
                }
            },
        )

    frames = StreamingCCRHandler.openai_chat_sse_frames(reply, include_usage=include_usage)

    async def _frames():
        for frame in frames:
            yield frame

    return StreamingResponse(_frames(), media_type="text/event-stream", headers=sse_headers)


def _responses_input_to_items(input_data: Any) -> list[dict[str, Any]]:
    """Normalize a Responses ``input`` field into an item list for CCR continuation.

    ``input`` is either a plain string or an already-item-shaped list; the
    CCR continuation loop needs a list it can append output/tool-result
    items onto.
    """
    if isinstance(input_data, list):
        return list(input_data)
    if isinstance(input_data, str) and input_data:
        return [{"role": "user", "content": input_data}]
    return []


def _responses_stateless_output_items(output_items: Any) -> list[dict[str, Any]]:
    """Return response items that can be replayed without provider state."""
    if not isinstance(output_items, list):
        return []
    return [
        item
        for item in output_items
        if isinstance(item, dict)
        and not (item.get("type") == "reasoning" and not item.get("encrypted_content"))
    ]


def _responses_stateless_input_items(input_data: Any) -> list[dict[str, Any]]:
    """Normalize input and remove reasoning items without encrypted content."""
    return _responses_stateless_output_items(_responses_input_to_items(input_data))


def _dedup_responses_output_items(
    items: list[dict[str, Any]],
    output_types: frozenset[str],
    count_tokens: Any = None,
    protected_call_ids: set[str] | None = None,
) -> tuple[int, int]:
    """Cross-turn verbatim de-dup over Responses tool-output items (mutates in place).

    A file re-read on the Responses path (e.g. Codex) comes back as a repeated
    ``function_call_output`` whose ``output`` string carries the same file body
    under per-call-varying ``Chunk ID`` / ``Wall time`` headers. Per-unit
    compression cannot fold that — it is inherently cross-item. This collects the
    tool-output ``.output`` strings in request order and runs the SAME
    prefix-monotonic, keep-earliest ``dedup_blocks`` the chat path uses: the
    earliest copy stays verbatim (it is the in-context reference and lives in the
    cached prefix), later duplicates fold to a one-line pointer. Longest-span
    matching folds the identical body and leaves the varying header intact.

    Returns ``(spans_folded, tokens_saved)`` — ``tokens_saved`` is 0 when no
    ``count_tokens`` callable is given. Never raises on malformed input.
    """
    try:
        from headroom.transforms.cross_turn_dedup import DedupBlock, dedup_blocks
    except Exception:
        return 0, 0

    locs: list[int] = []
    blocks: list[DedupBlock] = []
    for i, item in enumerate(items):
        if not isinstance(item, dict) or item.get("type") not in output_types:
            continue
        out = item.get("output")
        if isinstance(out, str) and out:
            locs.append(i)
            blocks.append(
                DedupBlock(
                    text=out,
                    turn=i,
                    protected=bool(
                        isinstance(item.get("call_id"), str)
                        and protected_call_ids
                        and item.get("call_id") in protected_call_ids
                    ),
                )
            )
    if len(blocks) < 2:
        return 0, 0

    deduped, stats = dedup_blocks(blocks)
    if not stats.get("spans_folded"):
        return 0, 0

    tokens_saved = 0
    for idx, orig, new in zip(locs, blocks, deduped):
        if new.text == orig.text:
            continue
        if count_tokens is not None:
            try:
                tokens_saved += max(0, int(count_tokens(orig.text)) - int(count_tokens(new.text)))
            except Exception:
                pass
        items[idx]["output"] = new.text
    return int(stats["spans_folded"]), tokens_saved


def _openai_responses_to_sse(response: dict[str, Any]) -> list[bytes]:
    """Convert a complete Responses API JSON body into an SSE stream.

    Used only for the buffered-CCR path: the client asked for ``stream: true``
    but we forced a non-streaming upstream call so CCR retrieval could be
    resolved server-side. We then have to replay the response as SSE.

    Some Responses clients read the whole answer off the terminal
    ``response.completed`` event, but others (OpenCode / the Vercel AI SDK)
    render output only from the *incremental* item/text events and show nothing
    when they are absent (#2410). So reconstruct the real event sequence:
    ``response.created`` -> ``response.in_progress`` -> per output item
    (``response.output_item.added``, and for message items the
    ``response.content_part.added`` / ``response.output_text.delta`` /
    ``response.output_text.done`` / ``response.content_part.done`` sequence) ->
    ``response.output_item.done`` -> ``response.completed`` -> ``[DONE]``.
    """
    events: list[bytes] = []
    seq = 0

    def _emit(event_type: str, extra: dict[str, Any]) -> None:
        nonlocal seq
        payload = {"type": event_type, "sequence_number": seq, **extra}
        events.append(f"event: {event_type}\ndata: {json.dumps(payload)}\n\n".encode())
        seq += 1

    output_items = response.get("output") or []
    created_response = {**response, "status": "in_progress", "output": []}
    _emit("response.created", {"response": created_response})
    _emit("response.in_progress", {"response": created_response})

    for out_idx, item in enumerate(output_items):
        if not isinstance(item, dict):
            continue
        item_id = item.get("id", f"item_{out_idx}")

        # ``output_item.added`` carries the item shell; message content streams
        # via the content-part events below, so start it empty there.
        if item.get("type") == "message":
            added_item = {k: v for k, v in item.items() if k != "content"}
            added_item["content"] = []
        else:
            added_item = item
        _emit("response.output_item.added", {"output_index": out_idx, "item": added_item})

        content = item.get("content")
        if item.get("type") == "message" and isinstance(content, list):
            for c_idx, part in enumerate(content):
                if not isinstance(part, dict):
                    continue
                loc = {"item_id": item_id, "output_index": out_idx, "content_index": c_idx}
                if part.get("type") in ("output_text", "text"):
                    text = part.get("text", "") or ""
                    _emit("response.content_part.added", {**loc, "part": {**part, "text": ""}})
                    if text:
                        _emit("response.output_text.delta", {**loc, "delta": text})
                    _emit("response.output_text.done", {**loc, "text": text})
                    _emit("response.content_part.done", {**loc, "part": part})
                else:
                    # Non-text part (e.g. refusal): add + done with the full part.
                    _emit("response.content_part.added", {**loc, "part": part})
                    _emit("response.content_part.done", {**loc, "part": part})

        _emit("response.output_item.done", {"output_index": out_idx, "item": item})

    _emit("response.completed", {"response": response})
    events.append(b"data: [DONE]\n\n")
    return events


def _openai_responses_from_sse(sse_text: str) -> dict[str, Any] | None:
    """Reassemble the final Responses API JSON body from an SSE stream.

    Inverse of ``_openai_responses_to_sse``, for upstreams that answer a
    ``stream: false`` request with a valid ``200 text/event-stream`` body
    (#2613). The terminal ``response.completed`` event carries the complete
    response object, so no delta accumulation is needed. Returns ``None``
    when no terminal event is present — the caller forwards the raw body
    unchanged in that case.
    """
    completed: dict[str, Any] | None = None
    data_lines: list[str] = []

    def _consume(lines: list[str]) -> None:
        nonlocal completed
        if not lines:
            return
        data_str = "\n".join(lines)
        if data_str == "[DONE]":
            return
        try:
            data = json.loads(data_str)
        except json.JSONDecodeError:
            return
        if isinstance(data, dict) and data.get("type") == "response.completed":
            response = data.get("response")
            if isinstance(response, dict):
                completed = response

    for raw_line in sse_text.split("\n"):
        line = raw_line.rstrip("\r")
        if not line:
            _consume(data_lines)
            data_lines = []
        elif line.startswith("data:"):
            # Per the SSE spec, strip at most one leading space after the colon.
            data_lines.append(line[5:].removeprefix(" "))
    _consume(data_lines)
    return completed


def _shape_openai_responses_for_output(
    payload: dict[str, Any],
    *,
    input_tokens: int,
    model: str,
    conversation_key: str | None = None,
    output_shaper_enabled: bool | None = None,
    credit_input_steering: bool = False,
) -> Any:
    """Apply OpenAI Responses output shaping and attach holdout labels.

    ``credit_input_steering``: see :func:`shape_openai_responses_request`; HTTP only.
    """
    from headroom.proxy.output_savings import (
        assign_arm,
        conversation_key_from_body,
        stratum_key,
        stratum_label,
    )
    from headroom.proxy.output_shaper import (
        OutputShaperSettings,
        ShapeResult,
        classify_openai_responses_input,
        output_holdout_fraction,
        resolve_verbosity_level,
        shape_openai_responses_request,
    )

    settings = OutputShaperSettings.from_env(enabled=output_shaper_enabled)
    result = ShapeResult()
    if not settings.enabled:
        return result

    assert result.labels is not None
    key = conversation_key or conversation_key_from_body(payload)
    arm = assign_arm(key, output_holdout_fraction())
    turn_kind = classify_openai_responses_input(payload.get("input")).value
    stratum = stratum_key(
        turn_kind=turn_kind,
        input_tokens=input_tokens,
        model=model or str(payload.get("model") or ""),
        has_tools=bool(payload.get("tools")),
    )
    result.labels.append(stratum_label(arm, stratum))
    if arm == "control":
        return result

    level, _source = resolve_verbosity_level(settings)
    shaped = shape_openai_responses_request(
        payload,
        settings=settings,
        level_override=level,
        credit_input_steering=credit_input_steering,
    )
    shaped.labels = [*result.labels, *(shaped.labels or [])]
    return shaped


def _append_unique_transforms(transforms: list[str], labels: list[str] | None) -> None:
    for label in labels or []:
        if label not in transforms:
            transforms.append(label)


def _openai_responses_payload_input_tokens(
    payload: dict[str, Any],
    token_provider: Any,
) -> int:
    try:
        tokenizer = token_provider.get_token_counter(str(payload.get("model") or ""))
        return max(0, int(tokenizer.count_text(_json_debug_dumps(payload))))
    except Exception:
        return max(0, _json_byte_len(payload) // 4)


def _openai_response_create_frame_input_tokens(
    raw_msg: str,
    token_provider: Any,
) -> int:
    try:
        parsed = json.loads(raw_msg)
    except json.JSONDecodeError:
        return 0
    if not isinstance(parsed, dict) or parsed.get("type") != "response.create":
        return 0
    payload = parsed.get("response") if isinstance(parsed.get("response"), dict) else parsed
    if not isinstance(payload, dict):
        return 0
    return _openai_responses_payload_input_tokens(payload, token_provider)


def _shape_openai_response_create_frame(
    raw_msg: str,
    *,
    input_tokens: int,
    conversation_key: str | None = None,
    output_shaper_enabled: bool | None = None,
) -> tuple[str, bool, list[str], str | None]:
    try:
        parsed = json.loads(raw_msg)
    except json.JSONDecodeError:
        return raw_msg, False, [], "non_json"
    if not isinstance(parsed, dict) or parsed.get("type") != "response.create":
        return raw_msg, False, [], "not_response_create"

    wrapped = isinstance(parsed.get("response"), dict)
    payload = parsed["response"] if wrapped else parsed
    if not isinstance(payload, dict):
        return raw_msg, False, [], "invalid_inner_payload"

    result = _shape_openai_responses_for_output(
        payload,
        input_tokens=input_tokens,
        model=str(payload.get("model") or ""),
        conversation_key=conversation_key,
        output_shaper_enabled=output_shaper_enabled,
    )
    labels = list(result.labels or [])
    if not result.changed:
        return raw_msg, False, labels, None

    if wrapped:
        parsed["response"] = payload
        return json.dumps(parsed), True, labels, None
    return json.dumps(payload), True, labels, None


# Interactive Responses turns are latency-sensitive. Fail open quickly rather
# than holding the session hostage on memory lookup.
RESPONSES_CONTEXT_SEARCH_TIMEOUT_SECONDS = 2.0

# Cap the wait for the first client frame after the WS handshake completes.
# A zombie or malicious client that accepts the upgrade but never sends the
# first response.create frame would otherwise hold a slot indefinitely and
# starve the session registry. 60 s is generous for real clients (Codex
# typically sends the first frame within a few hundred milliseconds of the
# accept) but short enough to bound the damage from a hung peer.
WS_FIRST_FRAME_TIMEOUT_SECONDS = 60.0

# Accepted values for ``config.mode`` on POST /v1/compress. Unset/None means
# the default marker-free pipeline. Anything else is a 400 rather than a
# silent fall-through to the default (a typo would otherwise look like it worked).
COMPRESS_MODES = ("ccr", "lossy_inline", "lossless_then_lossy", "lossless")

# Max wait for a sidecar session's turn lock, on the executor. MUST stay
# well below COMPRESSION_TIMEOUT_SECONDS: with an untimed acquire, a slow
# turn's 503-driven retries would park executor workers blocked on the lock
# doing no work, each recording timeout debt toward the compression
# quarantine. Failing the acquire raises TimeoutError, which maps to the
# session-mode 503 retry path.
_SESSION_TURN_LOCK_TIMEOUT_SECONDS = 10.0
# Retry-After on a session-mode 503 (timeout, or the session busy elsewhere).
_SESSION_RETRY_AFTER_SECONDS = "2"


def _extract_codex_handshake_headers(upstream: Any) -> list[tuple[str, str]]:
    """Return the ``x-codex-*`` headers from an upstream WS handshake response.

    OpenAI delivers the Codex subscription/rate-limit window only on the
    WebSocket handshake response headers (not in data frames). We forward
    that subset onto the client-facing 101 so Codex, ``/stats``, and the
    headroom-desktop gauge can all read the live window. Filtered strictly
    to ``x-codex-*`` -- never ``set-cookie``/``authorization``/etc.
    """
    resp = getattr(upstream, "response", None)
    headers = getattr(resp, "headers", None)
    if headers is None:
        return []
    raw_items = getattr(headers, "raw_items", None)
    try:
        items = list(raw_items()) if callable(raw_items) else list(headers.items())
    except Exception:
        return []
    out: list[tuple[str, str]] = []
    for name, value in items:
        name_str = name.decode("latin-1") if isinstance(name, bytes | bytearray) else str(name)
        if name_str.lower().startswith("x-codex-"):
            value_str = (
                value.decode("latin-1") if isinstance(value, bytes | bytearray) else str(value)
            )
            out.append((name_str, value_str))
    return out


def _infer_openai_cache_write_tokens(input_tokens: int, cache_read_tokens: int) -> int:
    """Infer OpenAI automatic prompt-cache writes from uncached input tokens.

    OpenAI reports prompt-cache reads as ``cached_tokens`` but does not expose a
    separate write counter. For dashboard observability, the uncached portion of
    a Codex/OpenAI request is the best available write-volume proxy. OpenAI has
    no write premium in our cache economics, so this affects cache-write
    counters, not dollar savings.
    """

    return max(input_tokens - cache_read_tokens, 0)


def _reported_cache_write(details: Any) -> int | None:
    """``input_tokens_details.cache_write_tokens``, or ``None`` when not reported."""
    if not isinstance(details, dict) or details.get("cache_write_tokens") is None:
        return None
    return usage_int(details.get("cache_write_tokens"))


def _hook_reported_write(final_write: int | None, hook_usage: Any) -> int | None:
    """The final response's reported write plus any turn-hook re-drives' writes.

    A final response without the field still carries the re-drives' reported
    writes: treating its own write as 0 prices the same as inferring it, since
    an inferred write is dropped from pricing anyway.
    """
    hook_writes = hook_usage.cache_write_tokens if hook_usage.extra_calls else 0
    if final_write is None:
        return hook_writes or None
    return final_write + hook_writes


def _openai_responses_cache_split(
    input_tokens: int, cached: int, reported_write: int | None
) -> tuple[int, int, int, bool]:
    """Split a Responses ``input_tokens`` total into ``(read, write, uncached, inferred)``.

    Responses usage now reports cache writes itself as
    ``input_tokens_details.cache_write_tokens``, billed at the write rate
    (above list input on current models). When present it is the truth and the
    three buckets are disjoint. Older responses omit it; the write is then
    inferred from the uncached slice and flagged, so pricing drops it rather
    than billing the same tokens twice.
    """
    if reported_write is not None:
        return cached, reported_write, max(input_tokens - cached - reported_write, 0), False
    return (
        cached,
        _infer_openai_cache_write_tokens(input_tokens, cached),
        max(input_tokens - cached, 0),
        True,
    )


_REWRITTEN_UNKEYED = "\0unkeyed"  # deferred bucket of rewritten frames naming no conversation


@dataclass
class _WsFrame:
    """A ``response.create`` sent upstream, until its response ends, with what
    its turn's record books: what compression removed from it and, when
    compression rewrote it, ``(conversation key, running total)`` (the frame's
    own figure, as an HTTP request carries its own)."""

    saved: int = 0
    attempted: int = 0
    rows: list[dict[str, Any]] = field(default_factory=list)
    tool_tags: dict[str, int] = field(default_factory=dict)
    conversation: tuple[str | None, int] | None = None
    # A record's baseline total, when it is not ``conversation``'s: that of its
    # conversation's newest-sent frame whose response has ended.
    baseline: int | None = None
    # The credit its conversation had when it was sent (``ConversationSavings.credit``).
    floor: int = 0
    # A record with no conversation of its own books these deferred conversations:
    # (key, cap, baseline, floor, saved) of each.
    parts: list[tuple[str, int, int, int, int]] = field(default_factory=list)
    seq: int = 0
    response_id: str | None = None
    failed: bool = False
    # The stream_id lane it was sent on (None: the default lane).
    lane: str | None = None

    def absorb(self, other: _WsFrame) -> None:
        """Take ``other``'s savings (never its running total)."""
        self.saved += other.saved
        self.attempted += other.attempted
        accumulate_savings(self.rows, other.rows)
        accumulate_tool_schema_tags(self.tool_tags, other.tool_tags)
        other.saved, other.attempted, other.rows, other.tool_tags = 0, 0, [], {}


class _WsTurnMeasures:
    """Pairs each ``response.create`` a WebSocket session sends upstream with
    its own response, so a turn's record books that frame's savings and
    running total, never those of a frame still awaiting its response.

    Upstream runs each ``stream_id`` lane first-in, first-out while different
    lanes interleave, so ``response.created`` binds the oldest frame without a
    response *on its event's lane* to the response id; a terminal event ends
    the frame bound to its id, whatever else is outstanding. Until an upstream
    has sent ``response.created`` it is taken not to (fallback): terminal
    events end the oldest frame on their lane, in send order. An event with no
    ``stream_id`` (a gateway that does not echo it) takes the default lane's
    oldest frame, else the oldest of the one lane outstanding; among several
    named lanes it binds nothing. A standalone
    ``error`` rejects the oldest frame without a response on its lane, which
    no later event will name, so it is retired; with every frame there bound,
    it fails the oldest response in progress on that lane that has not failed
    yet, which stays outstanding so its terminal event can still follow. An
    ``invalid_stream_id`` error names no lane: it rejects the oldest frame
    sent with a malformed ``stream_id`` (``_WS_MALFORMED_LANE``).

    A frame that does not complete with usage is deferred: its savings ride
    with the next completion with usage on the connection.

    A record carries the completed frame's own ``(conversation, running
    total)``, so a response that ends out of send order never borrows another
    conversation's, and books only the deferred savings of that conversation
    (and of frames compression did not rewrite): the funnel caps a keyed
    record at its running total, so another conversation's would be lost
    there. They wait, per conversation, for their own completion. A rewritten
    frame that names no conversation (``previous_response_id``) waits for the
    next record with no key, or the residual. A completed frame compression
    did not rewrite takes the pair of the newest deferred conversation, else
    of the newest rewritten frame that has ended; never of one still awaiting
    its response, and a keyed record never takes a pair of another key.

    A keyed record's cap is its own running total, or the largest total of the
    carried same-conversation bucket's frames if higher; its baseline
    (``_WsFrame.baseline``) is the total of the conversation's newest-sent frame
    that has ended (or that bucket's, if higher: those removals are credited
    now), so a response ending after a newer, shorter one books all its
    removals and leaves that baseline; an older response ending after it
    restores what the last record that priced the conversation left (the
    ledger's credit), whatever kind of record that was. While older frames of the conversation
    are still awaiting their response, they end against the credit they were
    sent with (``_WsFrame.floor``) while the baseline is the newest frame's, so a
    socket that closes first leaves nothing held. A record with no key books every
    deferred conversation as a part (``_WsFrame.parts``), each priced against its
    own credit; its other savings are new.
    Overflow past ``_MAX_DEFERRED_CONVERSATIONS`` waits with the rewritten-
    unkeyed savings, for a record with no key (no cap) or the residual.

    A failed frame stays listed, so its late terminal event still matches,
    but only the newest ``_MAX_FAILED_FRAMES`` do: a socket that fails
    responses without ever sending their terminal events keeps bounded state.
    """

    _MAX_FAILED_FRAMES = 16
    _MAX_DEFERRED_CONVERSATIONS = 16

    def __init__(self, ledger: ConversationSavings | None = None) -> None:
        self._ledger = ledger
        self._frames: list[_WsFrame] = []
        self._completed: _WsFrame | None = None
        # Deferred savings by conversation key (``None``: not rewritten); each
        # frame's ``conversation`` and ``seq`` are those of its newest frame.
        self._deferred: dict[str | None, _WsFrame] = {}
        self._named = False
        self._sent = 0
        # Per conversation key, the pair of its newest-sent rewritten frame
        # whose response has ended: what the funnel's baseline must hold.
        self._latest: dict[str, _WsFrame] = {}

    def _defer(self, frame: _WsFrame) -> None:
        if not (frame.saved or frame.attempted or frame.rows or frame.tool_tags):
            return  # nothing to carry: a zero bucket must not hand out a pair
        key = frame.conversation[0] if frame.conversation else None
        if frame.conversation is not None and key is None:
            key = _REWRITTEN_UNKEYED  # not the same as a frame nothing rewrote
        bucket = self._deferred.setdefault(key, _WsFrame())
        if frame.conversation is not None:
            # The bucket's total is the largest any of its frames carried: it
            # caps what a record books from it. The newest frame's total is the
            # baseline (``_latest``), not this.
            top = max(frame.conversation[1], bucket.conversation[1] if bucket.conversation else 0)
            bucket.conversation = (frame.conversation[0], top)
            bucket.seq = max(frame.seq, bucket.seq)
            bucket.floor = max(frame.floor, bucket.floor)
        bucket.absorb(frame)
        keyed = [k for k in self._deferred if k not in (None, _REWRITTEN_UNKEYED)]
        if len(keyed) > self._MAX_DEFERRED_CONVERSATIONS:
            # Bound the state: the oldest conversation's savings wait with the
            # rewritten-unkeyed ones, which only a record that can book them
            # (no key, so no cap) or the residual takes. Unkeyed buckets are
            # not counted against the bound.
            self._deferred.setdefault(_REWRITTEN_UNKEYED, _WsFrame()).absorb(
                self._deferred.pop(keyed[0])
            )

    def _end(self, frame: _WsFrame) -> None:
        key = frame.conversation[0] if frame.conversation else None
        known = self._latest.get(key) if key is not None else None
        if key is not None and (known is None or frame.seq > known.seq):
            self._latest.pop(key, None)
            self._latest[key] = _WsFrame(conversation=frame.conversation, seq=frame.seq)
            if len(self._latest) > 512:  # bound: the oldest conversation restarts
                self._latest.pop(next(iter(self._latest)))

    def _bound(self, response_id: str | None) -> _WsFrame | None:
        return next((f for f in self._frames if response_id and f.response_id == response_id), None)

    @staticmethod
    def _oldest_on(frames: list[_WsFrame], lane: str | None) -> _WsFrame | None:
        """The oldest of ``frames`` on ``lane``. A tagged event matches its
        lane exactly. An untagged one (a gateway that does not echo
        ``stream_id``) takes the default lane's oldest, else the oldest of the
        one lane ``frames`` sit on; with several named lanes it binds nothing
        rather than guess. A malformed lane never gets a response."""
        if lane is not None:
            return next((f for f in frames if f.lane == lane), None)
        live = [f for f in frames if f.lane != _WS_MALFORMED_LANE]
        lanes = {f.lane for f in live}
        if None in lanes:
            return next(f for f in live if f.lane is None)
        return live[0] if len(lanes) == 1 else None

    def _oldest_unbound(self, lane: str | None) -> _WsFrame | None:
        return self._oldest_on([f for f in self._frames if f.response_id is None], lane)

    def sent(self, frame: _WsFrame, lane: str | None = None) -> None:
        """A ``response.create`` went upstream on ``lane`` (``_ws_create_lane``)."""
        self._sent += 1
        frame.seq = self._sent
        frame.lane = lane
        if frame.conversation is not None:
            ledger = self._ledger or get_conversation_savings()
            frame.floor = ledger.credit(frame.conversation[0])
        self._frames.append(frame)

    def created(self, response_id: str | None, lane: str | None = None) -> None:
        frame = self._oldest_unbound(lane)
        if frame is not None and response_id:
            frame.response_id = response_id
            self._named = True

    def ended(self, response_id: str | None, *, completed: bool, lane: str | None = None) -> None:
        """``response.completed`` (``completed``: with usage), ``.failed`` or
        ``.incomplete``. An id no frame is bound to ends nothing, except in
        the fallback, where it ends the oldest frame on ``lane``."""
        frame = self._bound(response_id)
        if frame is None and not self._named:
            frame = self._oldest_unbound(lane)
        if frame is None:
            return
        self._frames.remove(frame)
        if frame.failed:  # an error already ended it; this is its late terminal event
            return
        self._end(frame)
        if not completed:
            self._defer(frame)
            return
        if self._completed is not None:  # a completion no record took
            self._defer(self._completed)
        self._completed = frame

    def errored(
        self, response_id: str | None, lane: str | None = None, code: str | None = None
    ) -> None:
        if lane is None and code == "invalid_stream_id":
            lane = _WS_MALFORMED_LANE  # upstream cannot name the lane it refused
        frame = self._bound(response_id)
        if frame is None:
            live = [f for f in self._frames if not f.failed]
            if lane is None:
                # Untagged: a default-lane frame, queued or running, owns it
                # before any named lane does; else the one lane outstanding.
                lanes = {f.lane for f in live if f.lane != _WS_MALFORMED_LANE}
                if None not in lanes:
                    if len(lanes) != 1:
                        return
                    lane = next(iter(lanes))
            frame = next((f for f in live if f.response_id is None and f.lane == lane), None)
            if frame is not None:
                self._frames.remove(frame)
            else:
                frame = next((f for f in live if f.lane == lane), None)
        if frame is not None:
            frame.failed = True
            self._end(frame)
            self._defer(frame)
            failed = [f for f in self._frames if f.failed]
            for old in failed[: -self._MAX_FAILED_FRAMES]:
                self._frames.remove(old)

    def take_completed(self) -> _WsFrame | None:
        """What the record of the completion just ended books: the completed
        frame's savings plus the deferred ones of its conversation (and of
        unrewritten frames), with the frame's own running total.
        ``None`` when that response did not complete with usage."""
        frame, self._completed = self._completed, None
        if frame is not None:
            own_key = frame.conversation[0] if frame.conversation else None
            # A keyed record books its conversation's deferred savings and the
            # unrewritten frames'; a record with no key has no total to cap
            # them, so it books every conversation's, rewritten-unkeyed ones
            # included (they wait for such a record or the residual).
            credited = 0  # the largest total among the deferred frames booked now
            for key in (own_key, None) if own_key is not None else list(self._deferred):
                bucket = self._deferred.pop(key, None)
                if bucket is None:
                    continue
                if (
                    own_key is None
                    and key not in (None, _REWRITTEN_UNKEYED)
                    and bucket.conversation
                ):
                    # No conversation of its own: price this one against its own credit.
                    cap = bucket.conversation[1]
                    # The ledger holds what the last record that priced it left.
                    left = (self._ledger or get_conversation_savings()).credit(key)
                    frame.parts.append((key, cap, max(left, cap), bucket.floor, bucket.saved))
                frame.absorb(bucket)
                frame.floor = max(frame.floor, bucket.floor) if own_key is not None else 0
                if own_key is not None and key == own_key and bucket.conversation:
                    # What the record books is capped at its running total, so
                    # the cap covers the same-conversation savings it carries.
                    credited = bucket.conversation[1]
                    frame.conversation = (
                        frame.conversation[0],
                        max(frame.conversation[1], credited),
                    )
            if own_key is not None and own_key in self._latest:
                # The baseline is the total of the newest-sent frame of this
                # conversation that has ended, which is not the booking cap
                # when a newer one ended first. It stays at or above what is
                # already credited: the deferred frames this record books.
                latest = self._latest[own_key]
                newest = latest.conversation
                # The newest-sent frame to end is re-based onto its own total
                # (a compaction lowers it). A later, older completion restores
                # what the last record that priced the conversation left,
                # whatever kind of record it was (keyed, a deferred part, or
                # none for a failed frame): a retry sent against that credit
                # must not be re-priced against a lower one.
                if latest.seq == frame.seq:
                    held = newest[1] if newest else 0
                else:
                    held = (self._ledger or get_conversation_savings()).credit(own_key)
                frame.baseline = max(held, credited)
            # Frames of these conversations older than the newest one that has
            # ended are still in flight: they end against the credit this
            # record leaves, which a later, shorter record must not lower.
            # Frames sent after this record's frame, still in flight, went out
            # against an older credit: they end against the baseline this
            # record leaves, as if it had ended before they were sent.
            if own_key:
                left = frame.conversation[1] if frame.baseline is None else frame.baseline
                credit = [(own_key, frame.conversation[1], frame.floor, left)]
            else:
                credit = []
            credit += [(k, cap, floor, base) for k, cap, base, floor, _saved in frame.parts]
            ledger = self._ledger or get_conversation_savings()
            for key, cap, floor, left in credit:
                floor = max(floor, ledger.credit(key))  # before this record prices
                latest = self._latest.get(key)
                for f in self._frames:
                    if f.failed or f.conversation is None or f.conversation[0] != key:
                        continue
                    if latest is not None and f.seq < latest.seq:
                        f.floor = max(f.floor, cap, floor)
                    elif f.seq > frame.seq:
                        f.floor = max(0, int(left))
        return frame

    def close(self) -> _WsFrame:
        """Session end: the savings no record booked, for the session's
        residual record."""
        leftover = _WsFrame()
        for frame in [*self._frames, *filter(None, [self._completed])]:
            leftover.absorb(frame)
        self._frames.clear()
        self._completed = None
        for bucket in self._deferred.values():
            leftover.absorb(bucket)
        self._deferred.clear()
        return leftover


def _deferrable_savings_delta(input_delta: int, saved_delta: int) -> int:
    """Gate a WS Responses turn's compression-savings delta on input accounting.

    ``tokens_saved`` accumulates at compression time (our own token count),
    while input tokens only arrive with a usage frame on
    ``response.completed``. A turn that was compressed but never completed
    (cancelled mid-response, upstream error) therefore shows
    ``saved_delta > 0`` with ``input_delta == 0`` — and recording that pair
    writes a savings-with-zero-spend checkpoint into the savings tracker,
    desyncing every downstream funnel (dashboards flag "savings but no
    spend"). Return 0 for that case so the caller defers the savings until a
    usage-carrying turn; non-positive deltas pass through unchanged so the
    recorded-total bookkeeping keeps its normal resync behaviour.
    """

    if saved_delta > 0 and input_delta <= 0:
        return 0
    return saved_delta


def _extract_responses_usage(event: dict[str, Any]) -> tuple[int, int, int, int, int, bool]:
    """Return input/output/cache usage from a Responses event.

    Codex WebSocket streams include usage on ``response.completed`` events.
    The shape mirrors HTTP Responses usage:
    ``response.usage.input_tokens`` plus
    ``response.usage.input_tokens_details.cached_tokens`` / ``cache_write_tokens``.
    The last element says whether the write was inferred (see
    :func:`_openai_responses_cache_split`).
    """

    if event.get("type") != "response.completed":
        return 0, 0, 0, 0, 0, True

    response = event.get("response")
    if not isinstance(response, dict):
        response = {}
    usage = response.get("usage") or event.get("usage")
    if not isinstance(usage, dict):
        return 0, 0, 0, 0, 0, True

    input_tokens = usage_int(usage.get("input_tokens"))
    output_tokens = usage_int(usage.get("output_tokens"))
    details = usage.get("input_tokens_details")
    cached, write, uncached, inferred = _openai_responses_cache_split(
        input_tokens,
        usage_int(details.get("cached_tokens")) if isinstance(details, dict) else 0,
        _reported_cache_write(details),
    )
    return input_tokens, output_tokens, cached, write, uncached, inferred


def prefers_http1_passthrough(base_url: str) -> bool:
    """Whether passthrough/streaming to this host must use HTTP/1.1.

    ChatGPT's Cloudflare edge issues a managed challenge to our HTTP/2
    fingerprint on sensitive account endpoints, and multiplexing large
    streaming request bodies over HTTP/2 can stall on flow-control windows.
    HTTP/1.1 avoids both issues.
    """
    host = (urlparse(base_url).hostname or "").lower()
    return host == "chatgpt.com" or host.endswith(".chatgpt.com")


_prefers_http1_passthrough = prefers_http1_passthrough


def _openai_outcome_provider(
    method: str, path: str, custom_base_url: str | None, upstream_base_url: str
) -> str:
    """Keep native and opaque forwarding on the same bounded provider taxonomy."""
    _, provider = _custom_base_passthrough_telemetry(method, path, custom_base_url or "")
    return provider or (
        CUSTOM_BASE_PROVIDER
        if custom_base_url
        else "xai"
        if _is_xai_upstream(upstream_base_url)
        else "openai"
    )


def _responses_live_user_items(items: list[Any], output_types: Any, *, per_turn: bool) -> set[int]:
    """Indexes of the user messages a Responses request leaves uncompressed.

    The newest user message stays intact. In replay mode
    (``HEADROOM_PREFIX_MODE=replay``) so does the newest one of every earlier
    turn: it was the newest when that turn went out, so it went out intact,
    and compressing it now would change bytes the provider cached. A turn ends
    at any item the model produced: an assistant message, or an item that is
    neither a message nor a tool output (a function call, reasoning).
    """
    live: set[int] = set()
    newest = -1
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        role = item.get("role")
        if item_type == "message" and role == "user":
            newest = idx
        elif per_turn and (
            role == "assistant" or item_type not in (None, "message", *output_types)
        ):
            if newest >= 0:
                live.add(newest)
            newest = -1
    if newest >= 0:
        live.add(newest)
    return live


class OpenAIHandlerMixin:
    """Mixin providing OpenAI API handler methods for HeadroomProxy."""

    cost_tracker: CostTracker | None = None

    async def _count_tokens_offloaded(self, model, messages):  # noqa: ANN001, ANN201
        from headroom.proxy.token_counting import count_tokens_offloaded

        return await count_tokens_offloaded(self, model, messages)

    OPENAI_RESPONSES_ROUTER_MIN_BYTES = 512
    OPENAI_RESPONSES_MESSAGE_ROUTER_MIN_BYTES = 8192
    OPENAI_RESPONSES_OUTPUT_TYPES = _RESPONSES_OUTPUT_ITEM_TYPES

    def _openai_responses_unit_cache(self) -> tuple[Any, OrderedDict[str, Any]]:
        with _OPENAI_RESPONSES_UNIT_CACHE_INIT_LOCK:
            lock = getattr(self, "_openai_responses_unit_cache_lock", None)
            if lock is None:
                lock = threading.RLock()
                self._openai_responses_unit_cache_lock = lock
            cache = getattr(self, "_openai_responses_unit_result_cache", None)
            if cache is None:
                cache = OrderedDict()
                self._openai_responses_unit_result_cache = cache
            return lock, cache

    def _get_openai_responses_cached_unit(self, key: str) -> Any | None:
        lock, cache = self._openai_responses_unit_cache()
        with lock:
            result = cache.get(key)
            if result is None:
                return None
            cache.move_to_end(key)
        if not _openai_responses_cached_ccr_markers_live(result):
            with lock:
                if cache.get(key) is result:
                    del cache[key]
            return None
        return _openai_responses_result_with_cache_hit(result)

    def _store_openai_responses_cached_unit(self, key: str, result: Any) -> None:
        from headroom.paths import retains_content

        if not retains_content():
            return  # HEADROOM_STATE=none: the result holds the unit's text
        lock, cache = self._openai_responses_unit_cache()
        with lock:
            cache[key] = result
            cache.move_to_end(key)
            while len(cache) > _OPENAI_RESPONSES_UNIT_CACHE_MAX_ENTRIES:
                cache.popitem(last=False)

    async def _observe_openai_responses_traffic(
        self,
        body: dict[str, Any],
        *,
        request_id: str,
        request_context: Any = None,
    ) -> None:
        """Feed one Responses HTTP request into the live traffic learner."""
        traffic_learner = getattr(self, "traffic_learner", None)
        if traffic_learner is None:
            return
        try:
            memory_handler = getattr(self, "memory_handler", None)
            if memory_handler and memory_handler.is_project_unresolved(request_context):
                return
            if (
                traffic_learner._backend is None
                and memory_handler
                and memory_handler.initialized
                and memory_handler.backend
            ):
                traffic_learner.set_backend(memory_handler.backend)

            learner_messages = _responses_input_to_learner_messages(
                body.get("instructions"),
                body.get("input", ""),
            )
            tool_results = traffic_learner.extract_tool_results_from_messages(learner_messages)
            for tool_result in tool_results[-5:]:
                await traffic_learner.on_tool_result(
                    tool_name=tool_result["tool_name"],
                    tool_input=tool_result["input"],
                    tool_output=tool_result["output"],
                    is_error=tool_result["is_error"],
                )
            await traffic_learner.on_messages(learner_messages)
        except Exception as exc:
            logger.debug("[%s] Traffic learner (responses): %s", request_id, exc)

    async def _observe_openai_chat_traffic(
        self,
        messages: list[dict[str, Any]],
        *,
        request_id: str,
        request_context: Any = None,
    ) -> None:
        """Feed one chat/completions request into the live traffic learner.

        The chat counterpart of :meth:`_observe_openai_responses_traffic`.
        Chat/completions clients (GitHub Copilot CLI, opencode, OpenAI SDKs)
        route here rather than through ``/v1/responses``, so without this call
        their tool results and user preferences never reached the learner even
        with Learn enabled (part of #2060). Chat messages are already
        ``role``/``content`` shaped, so ``on_messages`` consumes them directly;
        tool results use the OpenAI-format extractor.
        """
        traffic_learner = getattr(self, "traffic_learner", None)
        if traffic_learner is None:
            return
        try:
            memory_handler = getattr(self, "memory_handler", None)
            if memory_handler and memory_handler.is_project_unresolved(request_context):
                return
            if (
                traffic_learner._backend is None
                and memory_handler
                and memory_handler.initialized
                and memory_handler.backend
            ):
                traffic_learner.set_backend(memory_handler.backend)

            tool_results = traffic_learner.extract_tool_results_from_openai_messages(messages)
            for tool_result in tool_results[-5:]:
                await traffic_learner.on_tool_result(
                    tool_name=tool_result["tool_name"],
                    tool_input=tool_result["input"],
                    tool_output=tool_result["output"],
                    is_error=tool_result["is_error"],
                )
            await traffic_learner.on_messages(messages)
        except Exception as exc:
            logger.debug("[%s] Traffic learner (chat): %s", request_id, exc)

    async def _observe_openai_ws_response_create(
        self,
        inner_payload: dict[str, Any],
        *,
        seen_call_ids: set[str],
        baseline: bool,
        request_id: str,
        request_context: Any = None,
    ) -> None:
        """Feed one Codex WS ``response.create`` turn into the traffic learner.

        A long-lived Codex WebSocket resends the full transcript on every
        ``response.create`` (and replays it wholesale on reconnect/resume), so
        the HTTP one-shot ingestion would count the same tool results as new
        evidence over and over. This dedups per connection by tool-call id:

        * ``baseline=True`` (the first frame) records the already-present
          transcript as seen WITHOUT learning from it, so a reconnect that
          replays old turns adds no spurious evidence.
        * later frames learn only the tool results whose call id first appears
          after the baseline, then mark them seen.

        Preference extraction (:meth:`on_messages`) is skipped on the baseline
        frame and runs on later frames, where it already looks only at the most
        recent messages (the new turn).
        """
        traffic_learner = getattr(self, "traffic_learner", None)
        if traffic_learner is None:
            return
        try:
            memory_handler = getattr(self, "memory_handler", None)
            if memory_handler and memory_handler.is_project_unresolved(request_context):
                return
            if (
                traffic_learner._backend is None
                and memory_handler
                and memory_handler.initialized
                and memory_handler.backend
            ):
                traffic_learner.set_backend(memory_handler.backend)

            learner_messages = _responses_input_to_learner_messages(
                inner_payload.get("instructions"),
                inner_payload.get("input", ""),
            )
            tool_results = traffic_learner.extract_tool_results_from_messages(learner_messages)
            for tool_result in tool_results:
                call_id = tool_result.get("call_id") or ""
                # A result already seen on this connection (or baselined) is not
                # re-learned. Results without an id fall back to learn-once-per
                # -frame on non-baseline frames (still deduped by the learner's
                # own pattern accumulation).
                if call_id:
                    if call_id in seen_call_ids:
                        continue
                    seen_call_ids.add(call_id)
                if baseline:
                    continue
                await traffic_learner.on_tool_result(
                    tool_name=tool_result["tool_name"],
                    tool_input=tool_result["input"],
                    tool_output=tool_result["output"],
                    is_error=tool_result["is_error"],
                )
            if not baseline:
                await traffic_learner.on_messages(learner_messages)
        except Exception as exc:
            logger.debug("[%s] Traffic learner (ws): %s", request_id, exc)

    @staticmethod
    async def _run_ws_create_hooks(
        frame: Any, ws_headers: dict[str, str], connection_id: str
    ) -> bool:
        """Run ``on_responses_create`` on a WS create frame's inner payload.

        True when a hook changed it, so the caller re-serializes the frame.
        """
        inner = frame.get("response", frame) if isinstance(frame, dict) else None
        if not isinstance(inner, dict):
            return False
        return await run_responses_create_hooks(
            inner,
            headers=MappingProxyType(ws_headers),
            transport="websocket",
            connection_id=connection_id,
        )

    @staticmethod
    def _headroom_bypass_enabled(headers: Any) -> bool:
        """Return True when inbound headers request full passthrough."""
        return _headroom_bypass_enabled(headers)

    def _resolve_openai_upstream(self, request: Request) -> str:
        """Return the OpenAI upstream base URL for ``request``.

        Honors the ``x-headroom-base-url`` request header so OpenAI-compatible
        gateways (LiteLLM, CPA, self-hosted vLLM, Azure OpenAI) route through
        the dedicated ``/v1/chat/completions`` and ``/v1/responses`` handlers,
        not just the generic passthrough route that already honors it.

        When the header is absent, official Grok CLI requests (identified by
        ``x-xai-token-auth`` / Grok UA tokens) route to ``api.x.ai`` so a
        shared proxy started for Claude/Codex does not forward Grok session
        tokens to ``api.openai.com`` — but only while ``OPENAI_API_URL`` is
        still the default, so a configured gateway is never bypassed.
        Otherwise falls back to the configured ``OPENAI_API_URL``
        (``OPENAI_TARGET_API_URL``).
        """
        return self._openai_upstream_from(request, _resolve_openai_upstream_base(request.headers))

    def _openai_upstream_from(self, request: Request, custom: str | None) -> str:
        """Pick the upstream given this request's already-resolved override.

        Handlers resolve ``x-headroom-base-url`` once and pass that one result
        here and to ``merge_extra_headers``. Resolving it again could get a
        different DNS answer, so the destination and the extra-header trust
        check would be judging different upstreams.
        """
        if custom is not None:
            return custom
        if route_grok_to_xai(request.headers, self.OPENAI_API_URL):
            return XAI_API_URL
        return self.OPENAI_API_URL

    def _openai_extra_headers_for_upstream(self, upstream_base_url: str) -> dict[str, str] | None:
        """Return configured OpenAI extras for a direct non-xAI upstream.

        ``openai_extra_headers`` is operator-owned and scoped to the OpenAI
        target (an API key for a gateway, a tenant header, ...). ``api.x.ai`` is
        reached with the *client's* own xAI credential, so those extras must
        never travel there — ``merge_extra_headers`` overrides same-named keys,
        so a configured ``Authorization`` would both leak the operator's OpenAI
        credential and clobber the client's ``Bearer xai-...``.
        """
        if _is_xai_upstream(upstream_base_url):
            return None
        return self.config.openai_extra_headers

    @staticmethod
    def _strict_previous_turn_frozen_count(
        messages: list[dict[str, Any]],
        base_frozen_count: int,
    ) -> int:
        """Freeze all prior turns in cache mode; only the final OBSERVATION turn
        is mutable (the newest delta we compress-once-then-freeze).

        The newest observation is the compressible delta. Its role depends on the
        harness: text/back-tick harnesses (mini-swe-agent, Codex) append it as
        ``role:"user"``, but OpenAI function-calling harnesses (Kimi / any
        fireworks/OpenAI-compatible tool-based model) append it as ``role:"tool"``
        (and legacy function-calling as ``role:"function"``). Gating solely on
        ``role == "user"`` froze the ENTIRE conversation on every OpenAI
        tool-based turn — so NOTHING was ever compressed on those models (the
        delta was frozen before the content router saw it). Treat tool/function
        observations as the mutable tail too; assistant/system endings still
        freeze everything (they are not observations).
        """
        if not messages:
            return base_frozen_count
        final_idx = len(messages) - 1
        if messages[final_idx].get("role") in ("user", "tool", "function"):
            return final_idx
        return len(messages)

    @staticmethod
    def _restore_frozen_prefix(
        original_messages: list[dict[str, Any]],
        candidate_messages: list[dict[str, Any]],
        *,
        frozen_message_count: int,
    ) -> tuple[list[dict[str, Any]], int]:
        """Force frozen prefix bytes to match the original request exactly."""
        from headroom.cache.prefix_tracker import restore_frozen_prefix

        return restore_frozen_prefix(
            original_messages,
            candidate_messages,
            frozen_message_count=frozen_message_count,
        )

    def _compress_openai_responses_live_text_units_with_router(
        self,
        payload: dict[str, Any],
        *,
        model: str,
        request_id: str,
        timing: dict[str, float] | None = None,
        deadline_started_at: float | None = None,
        tool_names_by_call_id: dict[str, str] | None = None,
        resolve_token_counter: Any = None,
    ) -> tuple[dict[str, Any], bool, int, list[str], dict[str, int], list[str], int]:
        """Run ContentRouter on OpenAI Responses text units.

        ``resolve_token_counter`` returns the counter the caller counts this
        request with; pass it so the router's savings share the caller's unit
        (#5037). It is called only once the router actually needs a counter.

        This is the Responses provider scaffold: it extracts text-bearing
        request slots into provider-neutral ``CompressionUnit`` objects, lets
        the shared router enforce role/type policy and choose compressors, then
        splices accepted replacements back into the Responses payload. Opaque
        items such as reasoning, compaction, tool calls, and non-string outputs
        are intentionally not exposed as text units.
        """

        input_items = payload.get("input")
        messages_items = payload.get("messages")
        items = input_items if isinstance(input_items, list) else messages_items
        if not isinstance(items, list):
            return payload, False, 0, [], {}, [], 0
        try:
            from headroom.transforms.compression_batches import (
                CompressionBatchEntry,
                build_compression_batches,
                compress_batch_with_router,
            )
            from headroom.transforms.compression_units import (
                CompressionUnit,
                RoutedCompressionUnit,
                compress_unit_with_router,
                find_content_router,
            )
        except Exception as exc:
            logger.debug(
                "[%s] CompressionUnit adapter unavailable: %s",
                request_id,
                exc,
            )
            return payload, False, 0, [], {}, [], 0

        router = find_content_router(self.openai_pipeline)
        if router is None:
            logger.debug("[%s] OpenAI Responses ContentRouter unavailable", request_id)
            return payload, False, 0, [], {}, [], 0
        profile_kwargs = proxy_pipeline_kwargs(getattr(self, "config", None))
        unit_target_ratio = profile_kwargs.get("target_ratio")
        if unit_target_ratio is not None:
            unit_target_ratio = float(unit_target_ratio)
        # Earlier user turns follow the same compress_user_messages resolution
        # as the message pipeline (profile default, or an explicit override).
        compress_user_units = profile_kwargs.get("compress_user_messages") is not False

        try:
            tokenizer = (
                resolve_token_counter()
                if resolve_token_counter is not None
                else self.openai_provider.get_token_counter(model)
            )
        except Exception as exc:
            logger.debug(
                "[%s] OpenAI Responses ContentRouter tokenizer unavailable: %s",
                request_id,
                exc,
            )
            return payload, False, 0, [], {}, [], 0

        def _slot_texts(item: dict[str, Any]) -> list[tuple[str, tuple[str, int | None]]]:
            # Tool outputs and historical message text are eligible for
            # in-place compression. The current user message is filtered below.
            type_tag = item.get("type")
            if type_tag == "message":
                content = item.get("content")
                if isinstance(content, str):
                    return [(content, ("content", None))]
                if not isinstance(content, list):
                    return []
                return [
                    (part["text"], ("content_text", index))
                    for index, part in enumerate(content)
                    if isinstance(part, dict)
                    and part.get("type") in {"input_text", "output_text", "text"}
                    and isinstance(part.get("text"), str)
                ]
            if type_tag not in self.OPENAI_RESPONSES_OUTPUT_TYPES:
                return []
            output = item.get("output")
            if isinstance(output, str):
                return [(output, ("output", None))]
            if not isinstance(output, list):
                return []
            return [
                (part["text"], ("output_part", index))
                for index, part in enumerate(output)
                if isinstance(part, dict)
                and part.get("type") in {"input_text", "output_text"}
                and isinstance(part.get("text"), str)
            ]

        def _set_slot_text(
            item: dict[str, Any],
            slot: tuple[str, int | None],
            replacement: str,
        ) -> bool:
            kind, index = slot
            if kind == "output":
                item["output"] = replacement
                return True
            if kind == "output_part" and isinstance(index, int):
                output = item.get("output")
                if isinstance(output, list) and 0 <= index < len(output):
                    part = output[index]
                    if isinstance(part, dict) and part.get("type") in {"input_text", "output_text"}:
                        part["text"] = replacement
                        return True
            if kind == "content":
                item["content"] = replacement
                return True
            if kind == "content_text" and isinstance(index, int):
                content = item.get("content")
                if isinstance(content, list) and 0 <= index < len(content):
                    part = content[index]
                    if isinstance(part, dict) and part.get("type") in {
                        "input_text",
                        "output_text",
                        "text",
                    }:
                        part["text"] = replacement
                        return True
            return False

        # Map each Responses tool call to its name so that outputs belonging to
        # excluded tools (HEADROOM_EXCLUDE_TOOLS) can be protected from
        # compression. The chat/Anthropic paths get this via
        # ContentRouter._build_tool_name_map; the Responses payload carries the
        # name on the `function_call` (or Codex `custom_tool_call`) item and
        # the originating call_id on the matching output, so we correlate
        # them here.
        function_name_by_call_id = dict(tool_names_by_call_id or {})
        for item in items:
            if not isinstance(item, dict):
                continue
            if item.get("type") not in ("function_call", "custom_tool_call"):
                continue
            name = item.get("name")
            call_id = item.get("call_id")
            if name:
                # Hermes deferred tools arrive wrapped as `tool_call` with
                # the real name inside the arguments/input payload.
                name = unwrap_tool_call_name(name, item.get("arguments") or item.get("input"))
            if isinstance(name, str) and isinstance(call_id, str) and call_id:
                function_name_by_call_id[call_id] = name
        # Continuations may contain outputs only; observed WS names retain the
        # same unconditional retrieval guard as calls present in this payload.
        headroom_retrieve_call_ids = {
            call_id
            for call_id, name in function_name_by_call_id.items()
            if is_tool_excluded(name, ("headroom_retrieve",))
        }
        files = getattr(self, "file_retrieval", None)
        if files is not None:
            headroom_retrieve_call_ids |= files.fetched_call_ids(items)

        # Resolve the effective exclude set once (None -> built-in defaults),
        # mirroring ContentRouter's policy. exclude_tools already contains both
        # original and lowercased name variants (see _parse_exclude_tools), but
        # we also test the lowercased name defensively for case-insensitivity.
        from headroom.config import (
            DEFAULT_BYTE_EXACT_EXCLUDE_TOOLS,
            DEFAULT_EXCLUDE_TOOLS,
            DEFAULT_VERBATIM_EXCLUDE_TOOLS,
        )

        router_exclude_tools = getattr(router.config, "exclude_tools", None)
        effective_exclude_tools = (
            router_exclude_tools if router_exclude_tools is not None else DEFAULT_EXCLUDE_TOOLS
        )
        excluded_call_ids: set[str] = {
            call_id
            for call_id, fn_name in function_name_by_call_id.items()
            if is_tool_excluded(fn_name, effective_exclude_tools)
        }
        verbatim_excluded_call_ids: set[str] = {
            call_id
            for call_id, fn_name in function_name_by_call_id.items()
            if is_tool_excluded(fn_name, DEFAULT_VERBATIM_EXCLUDE_TOOLS)
        }
        # A file read is protected from the lossless FOLD — its bytes come back
        # as the model's `Edit(old_string=…)` anchor, so a rewrite costs a
        # missed edit — and from the cross-turn dedup below. Kept apart from
        # verbatim_excluded_call_ids because that set also stops the age-based
        # lossy fall-through (see DEFAULT_BYTE_EXACT_EXCLUDE_TOOLS).
        byte_exact_call_ids: set[str] = {
            call_id
            for call_id, fn_name in function_name_by_call_id.items()
            if is_tool_excluded(fn_name, DEFAULT_BYTE_EXACT_EXCLUDE_TOOLS)
        }

        # Read protection (HEADROOM_PROTECT_READS) — parity with the
        # chat/Anthropic path (ContentRouter.apply). Output of a file-READ
        # command (cat/nl/sed -n/head/tail/…) must stay verbatim: the agent
        # byte-patches against it, and lossy reads caused re-reads /
        # turn-inflation + resolve loss on SWE-bench. The Responses wire carries
        # the producing command in two shapes, both normalized by the shared
        # _tool_call_command_text helper:
        #   - function_call.arguments  (Copilot bash, Codex exec_command, …)
        #   - local_shell_call.action  (native Responses shell; argv or string)
        #   - custom_tool_call.input   (Codex code-mode `exec`: JavaScript calling
        #                               tools.exec_command({"cmd": …}))
        # Content is gated per-output by _read_output_should_be_protected so
        # confidently non-code DATA reads (lockfiles, JSON, logs, search) stay
        # compressible, exactly like the chat path.
        from headroom.transforms.content_router import (
            _custom_tool_call_commands,
            _is_read_command,
            _read_output_should_be_protected,
            _tool_call_command_text,
            read_protection_enabled,
        )

        read_command_by_call_id: dict[str, str] = {}
        if read_protection_enabled():
            for item in items:
                if not isinstance(item, dict):
                    continue
                item_type = item.get("type")
                if item_type == "function_call":
                    command = _tool_call_command_text(item.get("arguments"))
                elif item_type == "local_shell_call":
                    command = _tool_call_command_text(item.get("action"))
                elif item_type == "custom_tool_call":
                    # One script can run several commands; its single output is a
                    # read when any of them is, or when one's cmd is not a string
                    # literal and so might be (over-protecting only costs savings).
                    commands = _custom_tool_call_commands(item.get("input"))
                    command = next(
                        (c for c in commands if c is not None and _is_read_command(c)),
                        "exec_command(<cmd not a string literal>)" if None in commands else "",
                    )
                else:
                    continue
                call_id = item.get("call_id")
                if (
                    command
                    and isinstance(call_id, str)
                    and call_id
                    and (item_type == "custom_tool_call" or _is_read_command(command))
                ):
                    read_command_by_call_id[call_id] = command
        # Outputs protected by read-command detection. Also unioned into the
        # cross-turn dedup protection set below: a [↑…] fold of a read would
        # break the exact-bytes contract just like lossy compression would.
        read_protected_call_ids: set[str] = set()

        timing_sink: dict[str, float] = timing if timing is not None else {}

        def _add_timing(name: str, started_at: float) -> None:
            timing_sink[name] = (
                timing_sink.get(name, 0.0) + (time.perf_counter() - started_at) * 1000.0
            )

        extraction_started = time.perf_counter()
        candidates: list[tuple[int, tuple[str, int | None], str]] = []
        # Excluded-tool outputs that are losslessly foldable (grep/log/json):
        # (item_index, slot_ref, folded_text, original_text). Spliced after the
        # normal candidate compression — no ML, byte/data-lossless only.
        lossless_excluded: list[tuple[int, tuple[str, int | None], str, str]] = []
        live_user_item_idxs = _responses_live_user_items(
            items, self.OPENAI_RESPONSES_OUTPUT_TYPES, per_turn=prefix_replay_enabled()
        )
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type in self.OPENAI_RESPONSES_OUTPUT_TYPES:
                call_id = item.get("call_id")
                if isinstance(call_id, str) and call_id in headroom_retrieve_call_ids:
                    continue
                if isinstance(call_id, str) and call_id in read_command_by_call_id:
                    # Finalize by CONTENT (same gate as ContentRouter.apply):
                    # protect unless the output is confidently non-code DATA.
                    if _read_output_should_be_protected(
                        _responses_part_text(item.get("output")),
                        command=read_command_by_call_id[call_id],
                    ):
                        read_protected_call_ids.add(call_id)
                        continue
                if isinstance(call_id, str) and call_id in excluded_call_ids:
                    if call_id in verbatim_excluded_call_ids:
                        continue
                    # Protected from lossy compression — but grep/log/json output
                    # can still be losslessly compacted. Reuse the router helper
                    # so the Responses path matches the chat/Anthropic behavior.
                    # Note: when output is a content-part array, fold each text part
                    # individually using ("output_part", index) slots to preserve the
                    # array structure (non-text parts like images are left untouched).
                    # A file read skips the fold entirely: this is the Codex wire,
                    # where `read` really does return raw file bytes, so a fold here
                    # is exactly what breaks the next `Edit(old_string=…)`.
                    raw_output = item.get("output")
                    if call_id in byte_exact_call_ids:
                        pass  # byte-exact: no fold
                    elif isinstance(raw_output, list):
                        for pidx, part in enumerate(raw_output):
                            if (
                                isinstance(part, dict)
                                and part.get("type") in {"input_text", "output_text"}
                                and isinstance(part.get("text"), str)
                            ):
                                part_text = part["text"]
                                pf = router._lossless_compact_excluded(part_text)
                                if pf is not None:
                                    lossless_excluded.append(
                                        (idx, ("output_part", pidx), pf[0], part_text)
                                    )
                    else:
                        excl_out = _responses_part_text(raw_output)
                        fold = router._lossless_compact_excluded(excl_out) if excl_out else None
                        if fold is not None:
                            lossless_excluded.append((idx, ("output", None), fold[0], excl_out))
                    continue
                slots = _slot_texts(item)
                for text, slot_ref in slots:
                    candidates.append((idx, slot_ref, text))
            elif item_type == "message":
                if idx in live_user_item_idxs:
                    continue
                slots = _slot_texts(item)
                for text, slot_ref in slots:
                    candidates.append((idx, slot_ref, text))

        _add_timing("compression_live_unit_extraction", extraction_started)
        if not candidates and not lossless_excluded:
            return payload, False, 0, [], {}, [], 0

        deepcopy_started = time.perf_counter()
        updated = copy.deepcopy(payload)
        _add_timing("compression_payload_deepcopy", deepcopy_started)
        updated_input_items = updated.get("input")
        updated_messages_items = updated.get("messages")
        updated_items = (
            updated_input_items if isinstance(updated_input_items, list) else updated_messages_items
        )
        if not isinstance(updated_items, list):
            return payload, False, 0, [], {}, [], 0

        modified = False
        tokens_saved_total = 0
        # `attempted_input_tokens` is the *compressible* portion of the
        # request — only the tokens we actually fed to the router (i.e.
        # extracted units that passed the floor + role + cache_zone
        # gates). It excludes user messages, system prompts, prior-turn
        # assistant content, and other frozen prefix bytes. This is the
        # right denominator for the dashboard savings ratio: comparing
        # tokens_saved against tokens we ATTEMPTED to compress, not
        # against everything in the request.
        attempted_input_tokens = 0
        transforms: list[str] = []
        routed_units: list[RoutedCompressionUnit] = []

        unit_build_started = time.perf_counter()
        for item_idx, slot_ref, original_text in candidates:
            item = items[item_idx] if item_idx < len(items) else {}
            item_type = item.get("type", "unknown") if isinstance(item, dict) else "unknown"
            role = str(item.get("role") or "tool") if isinstance(item, dict) else "tool"
            metadata: dict[str, str] = {}
            if role == "assistant":
                metadata["compress_assistant"] = "true"
            if role == "user" and item_idx not in live_user_item_idxs and compress_user_units:
                metadata["compress_user"] = "true"
            min_bytes = (
                self.OPENAI_RESPONSES_MESSAGE_ROUTER_MIN_BYTES
                if item_type == "message"
                else self.OPENAI_RESPONSES_ROUTER_MIN_BYTES
            )
            unit = CompressionUnit(
                text=original_text,
                provider="openai",
                endpoint="responses",
                role=role,
                item_type=str(item_type),
                cache_zone="live",
                mutable=True,
                min_bytes=min_bytes,
                metadata=metadata,
            )
            routed_units.append(RoutedCompressionUnit(unit=unit, slot=(item_idx, slot_ref)))
        _add_timing("compression_unit_build", unit_build_started)

        # Per-category unit counts and the union of strategy chains, returned
        # to the caller with the compressed payload.
        units_by_category: dict[str, int] = {}
        strategy_chain_union: list[str] = []

        def _compress_routed_unit(
            routed: RoutedCompressionUnit,
        ) -> tuple[object, Any, float]:
            # `elapsed_ms` is pure compute time. Prior to the P2 scheduler
            # fix this was wall-clock-from-submit, which conflated
            # semaphore wait with real work — passthrough units showed
            # `elapsed_ms=60000+` in production logs even though they did
            # no work. With the semaphore deleted, this timer is honest.
            unit_started = time.perf_counter()
            result = compress_unit_with_router(
                routed.unit,
                router=router,
                tokenizer=tokenizer,
                target_ratio=unit_target_ratio,
                deadline_started_at=deadline_started_at,
            )
            elapsed_ms = (time.perf_counter() - unit_started) * 1000.0
            return routed.slot, result, elapsed_ms

        router_total_started = time.perf_counter()
        routed_results: list[tuple[object, Any, float] | None] = [None] * len(routed_units)
        unit_index_by_slot = {routed.slot: unit_idx for unit_idx, routed in enumerate(routed_units)}
        small_batch_entries: list[CompressionBatchEntry] = []
        large_unit_indexes: list[int] = []
        for unit_idx, routed in enumerate(routed_units):
            text_bytes = len(routed.unit.text.encode("utf-8", errors="replace"))
            if text_bytes < routed.unit.min_bytes:
                small_batch_entries.append(
                    CompressionBatchEntry(entry_id=f"u{unit_idx}", routed=routed)
                )
            else:
                large_unit_indexes.append(unit_idx)
        # A continuation (previous_response_id / conversation) carries only
        # items never forwarded before, so replay may batch them.
        incremental = bool(payload.get("previous_response_id") or payload.get("conversation"))
        if is_cache_mode(getattr(getattr(self, "config", None), "mode", "token")) or (
            prefix_replay_enabled() and not incremental
        ):
            # Appending outputs can push an old below-floor unit into a batch.
            # Preserve its first-forwarded bytes instead of retroactively
            # compressing it. Large units retain their per-unit result cache.
            small_batches, small_batch_skipped = [], small_batch_entries
        else:
            small_batches, small_batch_skipped = build_compression_batches(
                small_batch_entries,
                min_batch_bytes=self.OPENAI_RESPONSES_ROUTER_MIN_BYTES,
            )
        cache_misses: list[tuple[int, str, RoutedCompressionUnit]] = []
        cache_miss_followers: dict[str, list[int]] = {}
        for unit_idx in large_unit_indexes:
            routed = routed_units[unit_idx]
            cache_key = _openai_responses_unit_cache_key(
                routed.unit,
                model=model,
                target_ratio=unit_target_ratio,
            )
            cached = self._get_openai_responses_cached_unit(cache_key)
            if cached is not None:
                routed_results[unit_idx] = (routed.slot, cached, 0.0)
                continue
            if cache_key in cache_miss_followers:
                cache_miss_followers[cache_key].append(unit_idx)
                continue
            cache_miss_followers[cache_key] = []
            cache_misses.append((unit_idx, cache_key, routed))

        def _compress_and_store(
            unit_idx: int,
            cache_key: str,
            routed: RoutedCompressionUnit,
        ) -> tuple[int, str, tuple[object, Any, float]]:
            slot, result, elapsed_ms = _compress_routed_unit(routed)
            # File pointers expire independently of the Responses cache.
            # Re-render on later turns so a live tool output renews its file.
            if not getattr(getattr(router, "config", None), "file_retrieval", None):
                self._store_openai_responses_cached_unit(cache_key, result)
            return unit_idx, cache_key, (slot, result, elapsed_ms)

        def _record_routed_result(
            unit_idx: int,
            cache_key: str,
            routed_result: tuple[object, Any, float],
        ) -> None:
            routed_results[unit_idx] = routed_result
            _slot, result, _elapsed_ms = routed_result
            for follower_idx in cache_miss_followers.get(cache_key, []):
                routed_results[follower_idx] = (
                    routed_units[follower_idx].slot,
                    _openai_responses_result_with_cache_hit(result),
                    0.0,
                )

        # Each pool task runs in its own copy of this Context: the router binds
        # the request's deadline per task (see share_request_deadline), and
        # pool threads would otherwise keep that binding between requests.
        parallelism = _openai_responses_unit_parallelism()
        if len(cache_misses) > 1 and parallelism > 1:
            executor = _openai_responses_unit_executor()
            for start in range(0, len(cache_misses), parallelism):
                batch = cache_misses[start : start + parallelism]
                futures = [
                    executor.submit(contextvars.copy_context().run, _compress_and_store, *item)
                    for item in batch
                ]
                for future in as_completed(futures):
                    unit_idx, cache_key, routed_result = future.result()
                    _record_routed_result(unit_idx, cache_key, routed_result)
        else:
            for unit_idx, cache_key, routed in cache_misses:
                _record_routed_result(
                    unit_idx,
                    cache_key,
                    _compress_and_store(unit_idx, cache_key, routed)[2],
                )

        # Tail batches below the shared 512B floor keep the existing size-floor
        # result without entering the router or the unit-result cache.
        for entry in small_batch_skipped:
            unit_idx = unit_index_by_slot[entry.routed.slot]
            routed_results[unit_idx] = _compress_routed_unit(entry.routed)

        def _compress_batch(batch: Any) -> tuple[list[tuple[object, Any]], float]:
            batch_started = time.perf_counter()
            results = compress_batch_with_router(
                batch,
                router=router,
                tokenizer=tokenizer,
                target_ratio=unit_target_ratio,
                deadline_started_at=deadline_started_at,
            )
            return results, (time.perf_counter() - batch_started) * 1000.0

        def _record_batch_result(batch_result: tuple[list[tuple[object, Any]], float]) -> None:
            batch_results, elapsed_ms = batch_result
            elapsed_per_unit = elapsed_ms / len(batch_results) if batch_results else 0.0
            for slot, result in batch_results:
                routed_results[unit_index_by_slot[slot]] = (slot, result, elapsed_per_unit)

        if len(small_batches) > 1 and parallelism > 1:
            executor = _openai_responses_unit_executor()
            for start in range(0, len(small_batches), parallelism):
                batch_group = small_batches[start : start + parallelism]
                futures = [
                    executor.submit(contextvars.copy_context().run, _compress_batch, batch)
                    for batch in batch_group
                ]
                for future in as_completed(futures):
                    _record_batch_result(future.result())
        else:
            for batch in small_batches:
                _record_batch_result(_compress_batch(batch))

        ordered_routed_results = [result for result in routed_results if result is not None]

        for _, result, elapsed_ms in ordered_routed_results:
            router_chain = list(result.router_result.strategy_chain) if result.router_result else []
            router_content_type = (
                result.router_result.routing_log[0].content_type.value
                if result.router_result and result.router_result.routing_log
                else "unknown"
            )
            timing_sink["compression_unit_router_total"] = (
                timing_sink.get("compression_unit_router_total", 0.0) + elapsed_ms
            )
            timing_sink[f"compression_unit_router_strategy_{result.strategy}"] = (
                timing_sink.get(f"compression_unit_router_strategy_{result.strategy}", 0.0)
                + elapsed_ms
            )
            timing_sink[f"compression_unit_router_category_{result.reason_category}"] = (
                timing_sink.get(f"compression_unit_router_category_{result.reason_category}", 0.0)
                + elapsed_ms
            )
            record_unit = getattr(getattr(self, "metrics", None), "record_codex_ws_unit", None)
            if record_unit is not None:
                record_unit(
                    strategy=result.strategy,
                    reason_category=result.reason_category,
                    elapsed_ms=elapsed_ms,
                    text_bytes=result.text_bytes,
                    tokens_before=result.tokens_before,
                    tokens_after=result.tokens_after,
                    tokens_saved=result.tokens_saved,
                    modified=result.modified,
                    strategy_chain=router_chain,
                    content_type=router_content_type,
                    text_shape=_codex_ws_text_shape(result.original),
                )
            if elapsed_ms >= 1000.0:
                logger.info(
                    "[%s] WS /v1/responses slow compression unit "
                    "elapsed_ms=%.0f strategy=%s category=%s modified=%s "
                    "content_type=%s text_shape=%s bytes=%d min_bytes=%d "
                    "tokens_before=%d tokens_after=%d tokens_saved=%d "
                    "strategy_chain=%s",
                    request_id,
                    elapsed_ms,
                    result.strategy,
                    result.reason_category,
                    result.modified,
                    router_content_type,
                    _codex_ws_text_shape(result.original),
                    result.text_bytes,
                    result.min_bytes,
                    result.tokens_before,
                    result.tokens_after,
                    result.tokens_saved,
                    router_chain,
                )
        _add_timing("compression_units_router_loop", router_total_started)

        apply_started = time.perf_counter()
        for slot, result, _elapsed_ms in ordered_routed_results:
            item_idx, slot_ref = slot
            router_chain = list(result.router_result.strategy_chain) if result.router_result else []
            for s in router_chain:
                if s not in strategy_chain_union:
                    strategy_chain_union.append(s)
            cat = result.reason_category or "applied"
            units_by_category[cat] = units_by_category.get(cat, 0) + 1
            # A unit "reached the router" iff the result carries a
            # router_result OR was modified — both indicate we got
            # past the early gates. Units that were size-floored,
            # role-protected, or in a frozen cache_zone don't count.
            if result.router_result is not None or result.modified:
                attempted_input_tokens += result.tokens_before
            if not result.modified:
                continue

            target_item = updated_items[item_idx]
            if not isinstance(target_item, dict):
                continue
            if _set_slot_text(target_item, slot_ref, result.compressed):
                modified = True
                tokens_saved_total += result.tokens_saved
                for transform in result.transforms_applied:
                    if transform not in transforms:
                        transforms.append(transform)
        _add_timing("compression_unit_apply_results", apply_started)

        # Splice byte/data-lossless folds of excluded tool outputs (grep/log/
        # json). These skip the ML compressor entirely — the fold is already
        # information-preserving — so "excluded = no lossy" still holds.
        for e_idx, e_slot, e_folded, e_orig in lossless_excluded:
            e_target = updated_items[e_idx] if e_idx < len(updated_items) else None
            if not isinstance(e_target, dict):
                continue
            if _set_slot_text(e_target, e_slot, e_folded):
                modified = True
            e_before = tokenizer.count_text(e_orig)
            e_saved = e_before - tokenizer.count_text(e_folded)
            if e_saved > 0:
                tokens_saved_total += e_saved
            attempted_input_tokens += e_before
            if "router:excluded:lossless" not in transforms:
                transforms.append("router:excluded:lossless")

        # Cross-turn dedup over tool-output slots (Codex/Responses re-reads): a
        # repeated function_call_output.output folds to a one-line pointer to the
        # earlier copy. Per-unit compression above can't do this — it is
        # inherently cross-item. Keep-earliest + prefix-monotonic: the earlier
        # (cached-prefix) copy is never rewritten, so appending a turn does not
        # change cached bytes. Runs on the post-per-unit forms, mirroring the
        # chat path (ContentRouter._cross_turn_dedup_messages runs last there too).
        if getattr(router, "_cross_turn_dedup_enabled", False):
            dd_folded, dd_saved = _dedup_responses_output_items(
                updated_items,
                self.OPENAI_RESPONSES_OUTPUT_TYPES,
                tokenizer.count_text,
                protected_call_ids=(
                    headroom_retrieve_call_ids
                    | verbatim_excluded_call_ids
                    | byte_exact_call_ids
                    | read_protected_call_ids
                ),
            )
            if dd_folded:
                modified = True
                tokens_saved_total += dd_saved
                if "router:responses_cross_turn_dedup" not in transforms:
                    transforms.append("router:responses_cross_turn_dedup")

        return (
            updated,
            modified,
            tokens_saved_total,
            transforms,
            units_by_category,
            strategy_chain_union,
            attempted_input_tokens,
        )

    def _compress_openai_responses_payload(
        self,
        payload: dict[str, Any],
        *,
        model: str,
        request_id: str,
        timing: dict[str, float] | None = None,
        client: str | None = None,
        savings_tags: dict[str, Any] | None = None,
        deadline_started_at: float | None = None,
        conversation: str | None = None,
        tool_names_by_call_id: dict[str, str] | None = None,
        keep_tool_schemas: bool = False,
        proxy_steering: bool = False,
        token_counter: Any = None,
    ) -> tuple[dict[str, Any], bool, int, list[str], str | None, int, int, int]:
        """Compress an OpenAI Responses payload through the shared router.

        Provider adapters pass only the inner Responses payload here. This
        function is envelope-agnostic: it extracts Responses text slots into
        provider-neutral compression units, lets ContentRouter choose the
        compressor, then splices accepted replacements back into the payload.

        ``proxy_steering``: the output shaper wrote the steering block at the
        tail of ``instructions``; without it, any such block is the client's.

        ``token_counter`` is the counter the caller counted this request
        with. A caller that subtracts the returned ``tokens_saved`` from its
        own count must pass it (#5037); without it one counter is looked up
        for the whole payload.
        """

        timing_sink: dict[str, float] = timing if timing is not None else {}

        def _add_timing(name: str, started_at: float) -> None:
            timing_sink[name] = (
                timing_sink.get(name, 0.0) + (time.perf_counter() - started_at) * 1000.0
            )

        input_serialization_started = time.perf_counter()
        input_bytes = json.dumps(payload).encode("utf-8")
        _add_timing("compression_input_json_dump", input_serialization_started)
        working = payload
        modified = False
        tokens_saved = 0
        # What the turn hooks added (system prompt, tool definitions) and the
        # tool tokens they removed, netted at the single clamp below.
        _hook_growth = 0
        _hook_tool_saved = 0
        transforms: list[str] = []
        reason: str | None = None

        # One counter for the whole payload. Every before/after pair below is
        # subtracted, and the pairs are summed into tokens_saved, so they must
        # share one ruler; a fresh provider lookup per count does not promise
        # that (#5037). Resolved lazily so a payload that counts nothing does
        # not pay for a lookup, and a failed lookup still fails each count.
        _resolved_counter: list[Any] = [token_counter] if token_counter is not None else []

        def _counter() -> Any:
            if not _resolved_counter:
                _resolved_counter.append(self.openai_provider.get_token_counter(model))
            return _resolved_counter[0]

        tool_compaction_started = time.perf_counter()
        # Callers set keep_tool_schemas for a caller that identifies itself as
        # Codex (is_identified_codex_client). Codex sends one standard
        # instructions+tools prefix that OpenAI keeps cached across sessions.
        # Rewriting any byte of it costs that hit on every session's first
        # request. Measured on gpt-6.1-sol, Codex 0.167.0, both over HTTP:
        # 12,288 tokens cached direct, 0 through the proxy with only this
        # compaction applied, which saves 360 tokens a request. The opt-in
        # HEADROOM_TOOL_DESC_MAX_CHARS truncation below still applies: an
        # operator who sets it chose shorter descriptions over that hit.
        compacted_payload, tools_modified, tools_before_bytes, tools_after_bytes = (
            (working, False, 0, 0)
            if keep_tool_schemas
            else _compact_openai_responses_tools(working)
        )
        _add_timing("compression_tool_schema_compaction", tool_compaction_started)
        if tools_modified:
            working = compacted_payload
            modified = True
            reason = None
            transforms.append("openai:responses:tool_schema_compaction")
            try:
                tool_token_started = time.perf_counter()
                tokenizer = _counter()
                tokens_saved += max(
                    0,
                    tokenizer.count_text(_json_debug_dumps(payload.get("tools")))
                    - tokenizer.count_text(_json_debug_dumps(working.get("tools"))),
                )
                _add_timing("compression_tool_schema_token_count", tool_token_started)
            except Exception as e:
                logger.debug(
                    "[%s] tool schema compaction token count failed; savings not counted: %s",
                    request_id,
                    describe_exception(e),
                )

        # Layer 2: Tool description truncation (opt-in via
        # HEADROOM_TOOL_DESC_MAX_CHARS).
        try:
            from headroom.proxy.tool_schema_compaction import (
                compact_tool_descriptions,
                tool_desc_max_chars,
            )

            _desc_max = tool_desc_max_chars()
            if _desc_max > 0:
                _desc_compact_started = time.perf_counter()
                desc_payload, desc_modified, desc_before, desc_after = compact_tool_descriptions(
                    working, _desc_max
                )
                _add_timing("compression_tool_desc_compaction", _desc_compact_started)
                if desc_modified:
                    working = desc_payload
                    modified = True
                    transforms.append("openai:responses:tool_desc_compaction")
                    try:
                        tokenizer = _counter()
                        tokens_saved += max(
                            0,
                            tokenizer.count_text(_json_debug_dumps(payload.get("tools")))
                            - tokenizer.count_text(_json_debug_dumps(working.get("tools"))),
                        )
                    except Exception as e:
                        logger.debug(
                            "[%s] tool desc compaction token count failed; savings not counted: %s",
                            request_id,
                            describe_exception(e),
                        )
        except Exception as e:
            # Tool schemas are client content: log the failure, never its message.
            logger.warning(
                "[%s] tool desc compaction step failed: %s", request_id, describe_exception(e)
            )

        # Server-side Tool Search deferral (OpenAI Responses, gpt-5.4+): mark
        # non-core function/MCP tools defer_loading + inject {"type": "tool_search"}
        # so OpenAI keeps their heavy parameter schemas out of the model's context
        # until searched (every tool stays callable, cache preserved). No-op for
        # older models / small tool sets / clients already using tool search. The
        # deferred defs still ride in the request body (OpenAI needs them to load
        # on demand), so this is a provider-side context saving, not a request-byte
        # one — hence a transform tag but no tokens_saved claim. Skipped under
        # keep_tool_schemas: it rewrites the same cached tools prefix.
        from headroom.proxy.helpers import inject_tool_search_deferral_openai

        _deferred_tools = (
            working.get("tools")
            if keep_tool_schemas
            else inject_tool_search_deferral_openai(working.get("tools"), model, client=client)
        )
        if _deferred_tools is not working.get("tools"):
            if working is payload:
                working = copy.deepcopy(payload)
            working["tools"] = _deferred_tools
            modified = True
            transforms.append("openai:responses:tool_search_deferral")
            try:
                from headroom.proxy.savings_attribution import record_savings

                deferred = [
                    tool
                    for tool in _deferred_tools
                    if isinstance(tool, dict) and tool.get("defer_loading")
                ]
                # estimated, NOT realized — and the comment above this block
                # already says so ("a transform tag but no tokens_saved claim").
                # The deferred definitions still ride in the request body; the
                # saving is provider-side context exclusion we cannot observe in
                # any response field, so claiming it as realized overstates it.
                record_savings(
                    savings_tags if savings_tags is not None else {},
                    "tool_search",
                    tokens=_counter().count_text(_json_debug_dumps(deferred)),
                    realized=False,
                    estimated=True,
                )
            except Exception:
                logger.debug("tool-search savings attribution skipped", exc_info=True)

        # Turn hooks (opt-in extensions): a registered hook may inspect or rewrite
        # the outbound tools before we send — the extensible counterpart to the
        # built-in deferral above. Gated on the registry so it is a no-op (no copy,
        # no context construction) when no hook is registered.
        from headroom.proxy.turn_hooks import (
            TurnContext,
            accounting_call,
            registered_turn_hooks,
            run_request_hooks,
        )

        if registered_turn_hooks():
            if working is payload:
                working = copy.deepcopy(payload)
            # Match the ctx's `input or messages or []` truthy fallback so we write
            # back / re-count the SAME list the hook was handed.
            _msg_key = (
                "input"
                if working.get("input")
                else ("messages" if working.get("messages") else None)
            )
            _msgs_before = (working.get(_msg_key) if _msg_key else None) or []
            # Snapshot the pre-hook count BEFORE run_request_hooks — a hook may fold
            # in place, which would corrupt a post-hook "before" measurement.
            _mt_before = 0
            if _msg_key:
                try:
                    _mt_before = _counter().count_text(_json_debug_dumps(_msgs_before))
                except Exception:
                    _mt_before = 0

            def _count_responses_tools(value: Any) -> int:
                if not value:
                    return 0
                return _counter().count_text(_json_debug_dumps(value))

            # Loading is unreadable on OpenAI: a tool a hook un-defers is charged
            # as growth (hook_tool_counts), as the hook ledger does.
            _tools_snapshot = accounting_call(
                tools_before_hook, working.get("tools"), None, _count_responses_tools, savings_tags
            )
            # The Responses system prompt: `instructions`, or a leading system or
            # developer input item. On a continuation that item is a turn-level
            # note, and `instructions` holding only the output shaper's block is
            # not the client's prompt. The hook gets a copy, so an in-place edit
            # is not also a message delta, and is booked once, as a system delta.
            # The baseline is a copy too: it must not share the item's content
            # list, or a hook editing that item through ctx.messages would move
            # the baseline with it and the unchanged ctx.system would undo the edit.
            _system_item = (
                None if working.get("previous_response_id") else _leading_system_item(_msgs_before)
            )
            # Steering the shaper appended is not the client's either: the hook
            # sees and is measured against the client's part, and the block is
            # kept on write (_write_responses_system).
            _instructions = working.get("instructions")
            if proxy_steering:
                _instructions = _split_steering(_instructions)[0]
            _system_in_item = _system_item is not None and not _instructions
            if _system_in_item:
                _system_before = copy.deepcopy(_system_item.get("content"))
            else:
                _system_before = _instructions
            _req_ctx = TurnContext(
                provider="openai",
                model=str(model),
                messages=_msgs_before,
                system=copy.deepcopy(_system_before),
                tools=working.get("tools"),
                config=getattr(self, "config", None),
                tags=savings_tags if savings_tags is not None else {},
                count_messages=lambda value: _counter().count_text(_json_debug_dumps(value)),
                count_tools=_count_responses_tools,
                conversation=conversation,
            )

            # A system item is sent as ctx.system once that differs from the
            # baseline, overwriting any edit made to the item through the messages:
            # that edit is not sent, so it is not booked as a message delta either.
            def _measured_messages(ctx: TurnContext) -> Any:
                if not _system_in_item or _system_item is None:
                    return ctx.messages
                return _with_system_baseline(ctx.messages, _system_item, _system_before, ctx.system)

            # Streaming turns get fold-only hooks, same rule as the
            # chat-completions path. A hook that defers work to `on_response`
            # cannot run here: the response side is wired on the buffered branch
            # only, so on a real stream the shrink would land with no reload and
            # the model's injected tool call would be streamed straight to a
            # client that has no such tool. `stream` is not a parameter of this
            # method, but the payload it is compressing carries the flag.
            #
            # Read before CCR may force `stream:false` further down, so this is
            # the client's request rather than the effective one — conservative
            # in the safe direction: at worst a buffered-by-CCR turn misses a
            # saving, never a stranded tool call.
            run_request_hooks(
                _req_ctx,
                stream_safe_only=bool(payload.get("stream")),
                measured_messages=_measured_messages,
                # A rewrite of a system item the hooks removed is not sent
                # (_write_responses_system), so the ledger must not book it.
                system_forwarded=(
                    (lambda ctx: _system_item_index(ctx.messages, _system_item) is not None)
                    if _system_in_item and _system_item is not None
                    else None
                ),
            )
            if _req_ctx.tools is not working.get("tools"):
                working["tools"] = _req_ctx.tools
            # A hook may also fold the messages (replace or in-place). Write back a
            # replaced list — previously dropped on this path — then re-count so the
            # message-fold saving is both applied AND recorded in tokens_saved.
            if _msg_key and _req_ctx.messages is not _msgs_before:
                working[_msg_key] = _req_ctx.messages
            if _msg_key and _mt_before:
                try:
                    _mt_after = _counter().count_text(
                        _json_debug_dumps(_measured_messages(_req_ctx) or [])
                    )
                    # Signed: message text a hook added offsets its other savings.
                    tokens_saved += _mt_before - _mt_after
                except Exception as e:
                    logger.debug(
                        "[%s] turn-hook message fold token count failed; savings not counted: %s",
                        request_id,
                        describe_exception(e),
                    )
            if _req_ctx.system != _system_before:
                _written = _write_responses_system(
                    working,
                    _msg_key,
                    _system_item if _system_in_item else None,
                    _req_ctx.system,
                    proxy_steering=proxy_steering,
                )
                _sys_before = count_system_tokens(_req_ctx.count_messages, _system_before)
                _sys_after = count_system_tokens(_req_ctx.count_messages, _req_ctx.system)
                if _written and _sys_before is not None and _sys_after is not None:
                    if _sys_before > _sys_after and savings_tags is not None:
                        savings_tags[TURN_HOOK_SYSTEM_SAVED_TAG] = (
                            int(savings_tags.get(TURN_HOOK_SYSTEM_SAVED_TAG, 0) or 0)
                            + _sys_before
                            - _sys_after
                        )
                    elif _sys_after > _sys_before:
                        _hook_growth += _sys_after - _sys_before
            _tool_counts = (
                accounting_call(
                    hook_tool_counts,
                    _tools_snapshot,
                    working.get("tools"),
                    None,
                    _count_responses_tools,
                )
                if _tools_snapshot is not None
                else None
            )
            _tools_was, _tools_now = _tool_counts or (0, 0)
            _hook_growth += max(0, _tools_now - _tools_was)
            _hook_tool_saved = max(0, _tools_was - _tools_now)
            if _hook_tool_saved and savings_tags is not None:
                savings_tags["turn_hook_tools_saved_tokens"] = (
                    int(savings_tags.get("turn_hook_tools_saved_tokens", 0) or 0) + _hook_tool_saved
                )
                transforms.append(f"turn_hook:tools:{_hook_tool_saved}tok")
            modified = True
            transforms.append("openai:responses:turn_hook")

        live_units_started = time.perf_counter()
        (
            router_payload,
            router_modified,
            router_saved,
            router_transforms,
            units_by_category,
            strategy_chain,
            router_attempted_tokens,
        ) = self._compress_openai_responses_live_text_units_with_router(
            working,
            model=model,
            request_id=request_id,
            timing=timing_sink,
            deadline_started_at=deadline_started_at,
            tool_names_by_call_id=tool_names_by_call_id,
            resolve_token_counter=_counter,
        )
        _add_timing("compression_live_units_total", live_units_started)
        if router_modified:
            working = router_payload
            modified = True
            reason = None
            tokens_saved += int(router_saved)
            transforms.extend(router_transforms)
        elif not modified:
            reason = "router_no_compression"

        # Total tokens we *attempted* to compress on this pass:
        # router-fed unit tokens + the original (pre-compaction) tool
        # schema tokens we ran schema_compaction against. Excludes
        # instructions, user messages, prior assistant turns, and
        # other prefix bytes we never tried to touch — those belong
        # to the prefix-cache denominator, not the active-compression
        # one.
        attempted_input_tokens = int(router_attempted_tokens)
        if tools_modified:
            try:
                attempted_token_started = time.perf_counter()
                tokenizer = _counter()
                attempted_input_tokens += tokenizer.count_text(
                    _json_debug_dumps(payload.get("tools"))
                )
                _add_timing(
                    "compression_tool_schema_attempted_token_count",
                    attempted_token_started,
                )
            except Exception as e:
                logger.debug(
                    "[%s] tool schema attempted-token count failed: %s",
                    request_id,
                    describe_exception(e),
                )

        # Signed through every stage above, clamped once: a deficit comes off
        # the hooks' tool and system-prompt tags, then the tool-search credit.
        tokens_saved = net_hook_tool_saving(
            tokens_saved - _hook_growth, savings_tags, _hook_tool_saved
        )

        dedupe_started = time.perf_counter()
        deduped: list[str] = []
        for transform in transforms:
            if transform not in deduped:
                deduped.append(transform)
        _add_timing("compression_transform_dedupe", dedupe_started)

        output_serialization_started = time.perf_counter()
        output_bytes = json.dumps(working).encode("utf-8")
        _add_timing("compression_output_json_dump", output_serialization_started)
        return (
            working,
            modified,
            tokens_saved,
            deduped,
            reason,
            len(input_bytes),
            len(output_bytes),
            attempted_input_tokens,
        )

    async def _compress_openai_responses_payload_in_executor(
        self,
        payload: dict[str, Any],
        *,
        model: str,
        request_id: str,
        timeout: float = COMPRESSION_TIMEOUT_SECONDS,
        client: str | None = None,
        savings_tags: dict[str, Any] | None = None,
        conversation: str | None = None,
        tool_names_by_call_id: dict[str, str] | None = None,
        keep_tool_schemas: bool = False,
        output_arm_key: str | None = None,
        token_counter: Any = None,
        adds_retrieval_tool: Callable[[dict[str, Any]], bool] | None = None,
    ) -> tuple[dict[str, Any], bool, int, list[str], str | None, int, int, int, dict[str, float]]:
        """``conversation`` is the caller's ``turn_conversation_key``,
        derived before compression rewrites the body; turn hooks see it as
        ``TurnContext.conversation``. ``output_arm_key`` is the holdout key
        for output shaping, when the caller shapes this request again later.
        ``token_counter``: see ``_compress_openai_responses_payload``.

        ``adds_retrieval_tool`` tells, from the compressed body, whether the
        caller will add ``headroom_retrieve`` to it afterwards and answer the
        calls. Unless it will, or the client's own tools carry a retrieval
        tool, and ``tool_choice`` lets the model call it, items that gained a
        CCR marker go out as the client sent them
        (``restore_unredeemable_markers``)."""
        timing: dict[str, float] = {}
        client_input = payload.get("input")
        client_input = list(client_input) if isinstance(client_input, list) else None

        # Codex >= 0.149.0 nests tool definitions in `input` items of type
        # additional_tools; normalize to the classic top-level array before
        # shaping/compression so every downstream tools consumer engages.
        # Runs once per pass, ahead of the executor closure, and never breaks
        # forwarding.
        _restore_plan: list[dict[str, Any]] = []
        try:
            _lift_codex_additional_tools(
                payload,
                request_id=request_id,
                restore_plan=_restore_plan,
            )
        except Exception:  # pragma: no cover - defensive; never break forwarding
            # The plan is deliberately kept: if the lift raised after mutating
            # the payload, the restore is what undoes it.
            logger.warning(
                "[%s] additional_tools lift failed; continuing unlifted",
                request_id,
                exc_info=True,
            )

        deadline_started_at = _openai_responses_deadline_started_at(timeout)

        def _compress():  # noqa: ANN202
            # Output shaping (opt-in via HEADROOM_OUTPUT_SHAPER) runs before
            # compression so the turn classifier sees the client's input as
            # sent, and the steering/effort mutations ride the same rewrite
            # path as compression at every call site (HTTP /v1/responses, WS
            # first frame, WS subsequent frames). Runs inside the executor
            # closure so the extra payload serialization stays off the event
            # loop.
            _instructions_before = payload.get("instructions")
            shape_labels, shape_mutated = _shape_openai_responses_payload(
                payload,
                model=model,
                request_id=request_id,
                output_shaper_enabled=(shaper_enabled_for(getattr(self, "config", None))),
                conversation_key=output_arm_key,
            )
            compression_kwargs: dict[str, Any] = {
                "model": model,
                "request_id": request_id,
                "timing": timing,
                "client": client,
                "deadline_started_at": deadline_started_at,
            }
            if savings_tags is not None:
                compression_kwargs["savings_tags"] = savings_tags
            if conversation is not None:
                compression_kwargs["conversation"] = conversation
            if tool_names_by_call_id:
                compression_kwargs["tool_names_by_call_id"] = tool_names_by_call_id
            if keep_tool_schemas:
                compression_kwargs["keep_tool_schemas"] = True
            if payload.get("instructions") != _instructions_before:
                compression_kwargs["proxy_steering"] = True
            if token_counter is not None:
                compression_kwargs["token_counter"] = token_counter
            while True:
                try:
                    result = self._compress_openai_responses_payload(
                        payload,
                        **compression_kwargs,
                    )
                    break
                except TypeError as exc:
                    unsupported_kwarg = next(
                        (
                            name
                            for name in (
                                "savings_tags",
                                "client",
                                "timing",
                                "deadline_started_at",
                                "conversation",
                                "keep_tool_schemas",
                                "proxy_steering",
                                "token_counter",
                            )
                            if f"unexpected keyword argument '{name}'" in str(exc)
                            and name in compression_kwargs
                        ),
                        None,
                    )
                    if unsupported_kwarg is None:
                        raise
                    compression_kwargs.pop(unsupported_kwarg)
            if shape_labels:
                # Carry the shaper labels on the transforms channel so the
                # outcome funnel feeds the output-savings ledger
                # (outcome.py record_from_labels). The modified flag is
                # forced only when shaping actually mutated the payload, so
                # every call site's rewrite path serializes the shaped bytes.
                result = (
                    result[0],
                    result[1] or shape_mutated,
                    result[2],
                    [*shape_labels, *result[3]],
                    *result[4:],
                )
            return result

        result = await self._run_compression_in_executor(
            _compress,
            timeout=timeout,
        )

        # Restore the carrier Codex sent the definitions in. The lift is an
        # internal normalization for the tools consumers; the forwarded shape
        # must match what the client sent, or a stateful session loses its
        # tool surface after the first turn (0.36.3 regression from #3186).
        if _restore_plan and result and isinstance(result[0], dict):
            try:
                if not _restore_codex_additional_tools(
                    result[0],
                    _restore_plan,
                    request_id=request_id,
                ):
                    # The lifted shape is about to go out: a stateful client
                    # will lose its tools after this turn. Never silent.
                    logger.warning(
                        "[%s] additional_tools carrier could not be restored; "
                        "forwarding lifted shape (set "
                        "HEADROOM_CODEX_ADDITIONAL_TOOLS_LIFT=0 to opt out)",
                        request_id,
                    )
            except Exception:  # pragma: no cover - defensive
                logger.warning(
                    "[%s] additional_tools restore failed",
                    request_id,
                    exc_info=True,
                )

        # Judged on the body that goes upstream: hooks may change its tools, and
        # the caller may still add the retrieval tool.
        if client_input is not None and result and isinstance(result[0], dict):
            sent = result[0]
            sent_tools = sent.get("tools")
            offered = [
                *(sent_tools if isinstance(sent_tools, list) else ()),
                # Only Codex's tool-carrier items: a resent earlier call also
                # has a name, but declares nothing.
                *(
                    item
                    for item in sent.get("input") or []
                    if isinstance(item, dict) and item.get("type") == "additional_tools"
                ),
            ]
            if adds_retrieval_tool is not None and adds_retrieval_tool(sent):
                offered.append({"type": "function", "name": CCR_TOOL_NAME})
            if not retrieval_tool_offered(offered, sent.get("tool_choice")):
                result = _responses_result_without_unredeemable_markers(
                    result, client_input, request_id=request_id
                )
        if len(result) == 8:
            return (*result, timing)
        return result

    async def handle_openai_chat(
        self,
        request: Request,
    ) -> Response | StreamingResponse:
        """Handle OpenAI /v1/chat/completions endpoint."""
        if not hasattr(self, "pipeline_extensions"):
            from headroom.pipeline import PipelineExtensionManager

            self.pipeline_extensions = PipelineExtensionManager(discover=False)

        from fastapi import HTTPException
        from fastapi.responses import JSONResponse, Response

        from headroom.ccr import CCRToolInjector
        from headroom.proxy.helpers import (
            COMPRESSION_TIMEOUT_SECONDS,
            MAX_MESSAGE_ARRAY_LENGTH,
            MAX_REQUEST_BODY_SIZE,
            read_request_json_with_bytes,
        )
        from headroom.proxy.modes import is_cache_mode, is_token_mode
        from headroom.proxy.request_limit_policy import COMPRESSION_BODY_MAX_BYTES
        from headroom.utils import extract_user_query

        start_time = time.time()
        request_id = await self._next_request_id()

        # Phase F PR-F1: classify auth mode at request entry. The result
        # is stored on `request.state` so downstream handlers (cache
        # gates, header injection, lossy-compressor gates) read it
        # without re-classifying. Pure function, well under 10us.
        auth_mode = classify_auth_mode(request.headers)
        request.state.auth_mode = auth_mode
        logger.debug(f"[{request_id}] auth_mode_classified mode={auth_mode.value}")

        # Phase F PR-F3: resolve per-tenant TOIN key (header / hash /
        # global) and populate the request-scoped ContextVar that
        # SmartCrusher's deep-stack `record_compression` reads. See
        # `headroom/proxy/tenant_key.py` for the threat model and the
        # resolution rules.
        tenant_key, tenant_key_source = resolve_tenant_key(request)
        request.state.tenant_key = tenant_key
        request.state.tenant_key_source = tenant_key_source
        set_request_tenant_key(tenant_key)

        # Check request body size
        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > MAX_REQUEST_BODY_SIZE:
            return JSONResponse(
                status_code=413,
                content={
                    "error": {
                        "message": f"Request body too large. Maximum size is {MAX_REQUEST_BODY_SIZE // (1024 * 1024)}MB",
                        "type": "invalid_request_error",
                        "code": "request_too_large",
                    }
                },
            )

        # Parse request
        try:
            body, original_body_bytes = await read_request_json_with_bytes(request)
        except RequestBodyTooLarge:
            raise
        except (json.JSONDecodeError, ValueError) as e:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": invalid_request_body_message(e),
                        "type": "invalid_request_error",
                        "code": "invalid_json",
                    }
                },
            )
        model = body.get("model", "unknown")
        messages = body.get("messages", [])
        from headroom.telemetry.session import record_images

        # Before the soft-limit passthrough below, which skips the image stage.
        record_images(messages, request_id)
        custom_upstream_base_url = await _resolve_openai_upstream_base_async(request.headers)
        upstream_base_url = self._openai_upstream_from(request, custom_upstream_base_url)
        # Ghost text and next edits: CAPI does not serve these models. A
        # caller-chosen x-headroom-base-url is left alone, as in
        # select_passthrough_base_url.
        nes_base_url = (
            copilot_nes_base_url(model, upstream_base_url)
            if custom_upstream_base_url is None
            else None
        )
        if nes_base_url:
            upstream_base_url = nes_base_url
        handler_path_suffix = _resolve_openai_chat_handler_path(
            upstream_base_url,
            model,
        )
        handler_path = (
            _resolve_openai_handler_path(request.headers, handler_path=handler_path_suffix)
            if custom_upstream_base_url is not None
            else f"/v1{handler_path_suffix}"
        )
        headers = dict(request.headers.items())
        headers.pop("host", None)
        headers.pop("content-length", None)
        # The parsed body was already content-decoded upstream, so the bytes we
        # forward are plain JSON. A stale content-encoding makes OpenAI try to
        # decompress already-decoded JSON and reject it with HTTP 400 (#1542 —
        # same fix the /v1/responses path already carries).
        headers.pop("content-encoding", None)
        headers.pop("transfer-encoding", None)
        # Strip accept-encoding so httpx negotiates its own encoding.
        # Cloudflare Workers forward "br, zstd" which OpenAI may honor;
        # if httpx lacks brotli support the response body is undecipherable → 502.
        headers.pop("accept-encoding", None)
        tags = extract_tags(headers)
        from headroom.proxy.savings_attribution import bind_scope

        bind_scope(tags, request.scope)
        begin_turn(tags, dialect="openai_chat", inbound=original_body_bytes, model=model)
        client = classify_client(headers)
        # PR-A5 (P5-49): strip internal x-headroom-* from upstream-bound
        # headers AFTER `_extract_tags` reads them. Inbound bypass gating
        # uses `request.headers.get(...)` above; memory user-id reads
        # `request.headers` below. From this point on, `headers` is the
        # upstream-bound copy.
        from headroom.proxy.helpers import (
            _strip_internal_headers,
            apply_keep_last_turns,
            log_outbound_headers,
            merge_extra_headers,
        )

        _pre_strip_count_chat = sum(1 for k in headers if k.lower().startswith("x-headroom-"))
        headers = _strip_internal_headers(headers)
        # Configured backends own their destination and authentication, so they
        # retain the existing extra-header policy. The direct path selects
        # extras from the resolved OpenAI-compatible upstream. Direct custom
        # upstreams must also pass the operator-designated-host check before
        # receiving those extras.
        headers = merge_extra_headers(
            headers,
            self.config.openai_extra_headers
            if self.anthropic_backend is not None
            else self._openai_extra_headers_for_upstream(upstream_base_url),
            upstream_url=(None if self.anthropic_backend is not None else custom_upstream_base_url),
            config=self.config,
            provider="openai",
        )
        log_outbound_headers(
            forwarder="openai_chat_completions",
            stripped_count=_pre_strip_count_chat,
            request_id=request_id,
        )
        openai_chat_outcome_provider = _openai_outcome_provider(
            request.method, handler_path, custom_upstream_base_url, upstream_base_url
        )
        # Rate limiting
        if self.rate_limiter:
            rate_key = rate_limit_identity(request, headers)
            allowed, wait_seconds = await self.rate_limiter.check_request(rate_key)
            if not allowed:
                await self.metrics.record_rate_limited(
                    provider=openai_chat_outcome_provider, source="headroom"
                )
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limited. Retry after {wait_seconds:.1f}s",
                )

        # Budget check
        cost_tracker = self.cost_tracker
        if cost_tracker:
            allowed, remaining = cost_tracker.check_budget()
            if not allowed:
                raise HTTPException(
                    status_code=429,
                    detail=cost_tracker.budget_denial_detail(),
                )
        if len(original_body_bytes) > COMPRESSION_BODY_MAX_BYTES:
            from headroom.proxy.route_advice import resolver_for

            logger.info(
                "[%s] event=compression_passthrough reason=request_body_soft_limit "
                "bytes=%d threshold=%d",
                request_id,
                len(original_body_bytes),
                COMPRESSION_BODY_MAX_BYTES,
            )
            backend = resolver_for(self).for_request(
                request,
                body=body,
                native_providers=("openai",),
                upstream_url=upstream_base_url,
            )
            passthrough_model = body.get("model", "unknown")
            if not isinstance(passthrough_model, str):
                passthrough_model = "unknown"
            if backend is not None:
                return await self._handle_backend_passthrough(
                    body,
                    headers,
                    backend,
                    "openai",
                    passthrough_model,
                    request_id,
                    start_time,
                    tags,
                )
            handler_path = _resolve_openai_chat_forward_path(
                request.headers, custom_upstream_base_url
            )
            url = _append_request_query(
                build_copilot_upstream_url(upstream_base_url, handler_path),
                request.url.query,
            )
            assert self.http_client is not None, "http_client must be initialized"
            upstream_request = self.http_client.build_request(
                request.method, url, headers=headers, content=original_body_bytes
            )
            return await self.handle_passthrough(
                request,
                upstream_base_url,
                endpoint_name="chat/completions",
                provider=openai_chat_outcome_provider,
                openai_key_fallback=True,
                _upstream_request=upstream_request,
                _model=passthrough_model,
                _start_time=start_time,
            )

        # O1 (2026-09-27 perf audit): the snapshot of the original
        # conversation aliases the live list unless hooks, pipeline extensions
        # or turn hooks are configured; those can mutate `messages` in place
        # (pre_compress receives the live list), so then it is an
        # independently owned copy (see snapshot_original_messages).
        from headroom.proxy.helpers import snapshot_original_messages

        original_client_messages = snapshot_original_messages(
            messages, hooks=self.config.hooks, extensions=self.pipeline_extensions
        )
        input_event = self.pipeline_extensions.emit(
            PipelineStage.INPUT_RECEIVED,
            operation="proxy.request",
            request_id=request_id,
            provider="openai",
            model=model,
            messages=messages,
            tools=body.get("tools"),
            metadata={"path": handler_path, "stream": body.get("stream", False)},
        )
        if input_event.messages is not None:
            messages = input_event.messages
            original_client_messages = snapshot_original_messages(
                messages, hooks=self.config.hooks, extensions=self.pipeline_extensions
            )
        if input_event.tools is not None:
            body["tools"] = input_event.tools

        # Validate message array size
        if len(messages) > MAX_MESSAGE_ARRAY_LENGTH:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": f"Message array too large ({len(messages)} messages). "
                        f"Maximum is {MAX_MESSAGE_ARRAY_LENGTH}.",
                        "type": "invalid_request_error",
                        "code": "invalid_request",
                    }
                },
            )

        stream = body.get("stream", False)

        # Learn from the original client payload before memory context or
        # compression mutates it, mirroring the Responses and Anthropic
        # ingestion paths. Without this, chat/completions traffic (Copilot CLI,
        # opencode, OpenAI SDKs) fed nothing to the learner (part of #2060).
        # Bypass: skip ALL compression for explicit opt-out
        _bypass = self._headroom_bypass_enabled(request.headers)
        if _bypass:
            logger.info(f"[{request_id}] Bypass: skipping compression (header)")

        # Image compression: tile alignment + ML-based technique routing.
        # Gated on ImageCompressionDecision — same value-type pattern
        # as CompressionDecision + MemoryDecision; locks bypass-respect
        # in tests so a future site can't drift.
        from headroom.proxy.image_compression_decision import ImageCompressionDecision
        from headroom.telemetry.session import record_image_compression

        _image_decision = ImageCompressionDecision.decide(
            headers=request.headers, config=self.config, messages=messages
        )
        # tags is populated downstream at L1229 — defer apply_to_tags
        # to where the tags dict exists. The decision is captured here
        # so the conditional is uniform with the other gates.
        images_compressed = False
        if _image_decision.should_compress:
            from headroom.proxy.helpers import _get_image_compressor

            compressor = None
            try:
                compressor = _get_image_compressor()
                if compressor and compressor.has_images(messages):
                    images_compressed = True
                    messages, image_result = await run_image_compression_isolated(
                        messages,
                        provider="openai",
                        timeout=COMPRESSION_TIMEOUT_SECONDS,
                    )
                    if image_result is not None:
                        record_image_compression(image_result["technique"], request_id)
                        logger.info(
                            f"[{request_id}] Image: {image_result['technique']} "
                            f"({image_result['savings_percent']:.0f}% saved, "
                            f"{image_result['original_tokens']} → "
                            f"{image_result['compressed_tokens']} tokens)"
                        )
            except Exception as e:
                # Image compression is best-effort — fail open on timeout/error and
                # forward the original messages, matching the text path.
                logger.warning(f"[{request_id}] Image compression failed: {type(e).__name__}: {e}")
            finally:
                if compressor and hasattr(compressor, "close"):
                    compressor.close()
        # The guard's pin for a client-chosen upstream lasts 60 s and image
        # compression can run longer. If the pin lapsed, check the same URL again
        # (off the event loop) so the connection has a current pin. The
        # destination is not chosen again: if the host no longer passes, the
        # request is refused.
        if (
            images_compressed
            and custom_upstream_base_url is not None
            and _upstream_pin_lapsed(custom_upstream_base_url)
            and not await is_safe_upstream_url_async(custom_upstream_base_url)
        ):
            logger.warning(
                "[%s] rejecting x-headroom-base-url that no longer passes the guard", request_id
            )
            raise HTTPException(status_code=400, detail="Rejected unsafe upstream base URL")

        # Surface the image-compression decision (computed earlier) into
        # tags now that the tags dict exists. Same observability pattern
        # the funnel uses for passthrough_reason + memory_skip_reason.
        _image_decision.apply_to_tags(tags)
        handler_path = _resolve_openai_chat_forward_path(request.headers, custom_upstream_base_url)
        _, custom_chat_provider = _custom_base_passthrough_telemetry(
            request.method,
            handler_path,
            custom_upstream_base_url or "",
        )
        # Keep upstream labels and xAI routing ahead of model-based DeepSeek reporting.
        # Unknown custom hosts remain in the fixed custom bucket.
        openai_chat_outcome_provider = custom_chat_provider or (
            "xai"
            if _is_xai_upstream(upstream_base_url)
            else provider_label_from_model(model)
            or (CUSTOM_BASE_PROVIDER if custom_upstream_base_url else "openai")
        )

        # Memory: Get user ID when memory is enabled. Reads `request.headers`
        # directly because `headers` was stripped of `x-headroom-*` for the
        # upstream-bound copy (PR-A5).
        memory_user_id: str | None = None
        memory_request_ctx = None
        if self.memory_handler:
            memory_user_id = resolve_memory_identity(request)
            # Per-project memory routing (GH #462). Built once per request
            # so every save/search/inject resolves to the same workspace.
            from headroom.memory.storage_router import (
                RequestContext as _MemRequestContext,
            )
            from headroom.memory.storage_router import (
                extract_system_prompt as _extract_sys_prompt,
            )

            memory_request_ctx = _MemRequestContext(
                headers=dict(request.headers),
                system_prompt=_extract_sys_prompt(body),
                base_user_id=memory_user_id,
                project_root_override=(
                    getattr(self.memory_handler.config, "project_root_override", "") or None
                ),
                key_strategy=project_key_strategy_from_config(getattr(self, "config", None)),
            )

        await self._observe_openai_chat_traffic(
            original_client_messages,
            request_id=request_id,
            request_context=memory_request_ctx,
        )

        # Canonical memory-injection gate (parallels Anthropic). Pre-
        # PR-this the inline conjunction at the memory site silently
        # ignored `x-headroom-bypass: true`, mutating request bytes
        # under the user's "don't touch my bytes" signal.
        from headroom.proxy.helpers import get_memory_injection_mode
        from headroom.proxy.memory_decision import MemoryDecision
        from headroom.proxy.memory_query import MemoryQuery

        memory_decision = MemoryDecision.decide(
            headers=request.headers,
            memory_handler=self.memory_handler,
            memory_user_id=memory_user_id,
            mode_name=get_memory_injection_mode(),
        )
        memory_decision.apply_to_tags(tags)
        # Memory-affected requests must not share response-cache entries
        # across scopes: the injected context (or memory-tool answer) is
        # derived from the caller's memory scope, not the raw request.
        memory_scope, tracker_partition = resolve_memory_scope(
            decision=memory_decision,
            memory_handler=self.memory_handler,
            user_id=memory_user_id,
            request_context=memory_request_ctx,
            mode=getattr(self.config, "mode", None),
        )
        memory_context_injectable = tracker_partition is not None

        # Snapshot cache-key fields ONCE here (pre-upstream), reused verbatim
        # at the cache.set site below — re-reading body at set risks a mutated
        # body (e.g. tools reassigned) and a key mismatch (#327). OpenAI's
        # system prompt lives inside `messages` (already in the key), so it is
        # not folded separately. Fold in the response-shaping fields the request
        # forwards — else two requests with identical messages but a different
        # reasoning_effort / response_format / sampling config collide and the
        # second caller is served a response made under other semantics (#1473
        # review). Transport/metadata fields (stream, store, user, service_tier)
        # and the deprecated functions API are intentionally excluded.
        cache_key_fields = {
            # The resolved upstream is request-local when x-headroom-base-url
            # is present. Responses from separate gateways are not equivalent
            # even when their model/messages fields match (#3346).
            "upstream_base_url": upstream_base_url,
            "tools": body.get("tools"),
            "tool_choice": body.get("tool_choice"),
            "response_format": body.get("response_format"),
            "parallel_tool_calls": body.get("parallel_tool_calls"),
            "temperature": body.get("temperature"),
            "top_p": body.get("top_p"),
            "max_tokens": body.get("max_tokens") or body.get("max_completion_tokens"),
            "stop": body.get("stop"),
            "seed": body.get("seed"),
            "presence_penalty": body.get("presence_penalty"),
            "frequency_penalty": body.get("frequency_penalty"),
            "logit_bias": body.get("logit_bias"),
            "n": body.get("n"),
            "logprobs": body.get("logprobs"),
            "top_logprobs": body.get("top_logprobs"),
            "reasoning_effort": body.get("reasoning_effort"),
            "verbosity": body.get("verbosity"),
            "modalities": body.get("modalities"),
        }
        # Voice and output format shape an audio reply as much as modalities
        # does; without them a voice/format change replays other audio (#4276).
        # Only keyed when sent, so requests without audio keep their old keys.
        if body.get("audio") is not None:
            cache_key_fields["audio"] = body["audio"]
        # Snapshot the lookup messages too. `messages` is the primary cache
        # key component, but the pre_compress hook below reassigns it, so
        # caching the response under the live `messages` would store it under a
        # different key than it was looked up by — the cache would never hit
        # and would fill with unreachable entries. Reuse this raw snapshot
        # verbatim at cache.set (the same reason cache_key_fields is
        # snapshotted here, #327). Image compression above also rebinds
        # `messages`, but it runs before this snapshot, so its output is already
        # captured — keep this snapshot after image compression, or a reorder
        # silently reintroduces the drift.
        cache_lookup_messages = copy.deepcopy(messages) if self.cache and not stream else messages
        # Response-cache partition: a cached response is only ever replayed to a
        # caller presenting the same provider credentials and principal (01-F15).
        # Snapshotted with the key fields so lookup and store agree. None means
        # the principal could not be established: skip the cache entirely.
        # Only resolved when the cache can be used, so streaming and
        # cache-disabled requests never pay for identity resolution.
        cache_partition = (
            compute_request_cache_partition(request, memory_scope=memory_scope)
            if self.cache and not stream and not memory_context_injectable
            else None
        )
        # Check cache
        if self.cache and not stream and cache_partition is not None:
            cached = await self.cache.get(
                messages, model, partition=cache_partition, **cache_key_fields
            )
            if cached:
                self.pipeline_extensions.emit(
                    PipelineStage.INPUT_CACHED,
                    operation="proxy.request",
                    request_id=request_id,
                    provider="openai",
                    model=model,
                    messages=messages,
                    metadata={"cache_hit": True, "path": handler_path},
                )
                # Response-cache hit: same pattern as the anthropic
                # cache-hit site. ``from_response_cache=True`` is the
                # distinct signal that the proxy served from its own
                # semantic cache (not upstream prompt cache).
                _cache_hit_latency = (time.time() - start_time) * 1000
                await self._record_request_outcome(
                    RequestOutcome(
                        request_id=request_id,
                        provider=openai_chat_outcome_provider,
                        model=model,
                        original_tokens=0,
                        optimized_tokens=0,
                        output_tokens=0,
                        tokens_saved=0,
                        attempted_input_tokens=0,
                        from_response_cache=True,
                        total_latency_ms=_cache_hit_latency,
                        num_messages=len(messages),
                        tags=tags,
                        client=client,
                    )
                )

                # Strip the stored response's wire-framing headers, and its
                # content-type: the entry carries whatever the *producing*
                # upstream sent, and replaying that framing over a different
                # connection breaks the body — a stale
                # ``transfer-encoding: chunked`` makes the client parse plain
                # JSON as chunked frames and read nothing out of an HTTP 200
                # (#3019, same reasoning as #2952 on the Anthropic twin).
                response_headers = _sanitize_forwarded_response_headers(
                    cached.response_headers,
                    "content-type",
                )

                # A cache hit answers without touching the upstream, so it
                # emits no outbound_request line and no upstream stage
                # timings. Log it, or a served-from-cache turn looks exactly
                # like a turn that died silently (#3019).
                logger.info(
                    f"[{request_id}] RESPONSE-CACHE-HIT: model={safe_id(model)} "
                    f"bytes={len(cached.response_body)} "
                    f"age_s={(datetime.now() - cached.created_at).total_seconds():.0f} "
                    f"hits={cached.hit_count}"
                )

                return Response(
                    content=cached.response_body,
                    headers=response_headers,
                    media_type="application/json",
                )

        # Token counting (offloaded off the event loop — GH #1701)
        tokenizer, original_tokens = await self._count_tokens_offloaded(model, messages)

        if self.rate_limiter:
            allowed, wait_seconds = await self.rate_limiter.check_tokens(rate_key, original_tokens)
            if not allowed:
                await self.metrics.record_rate_limited(provider=openai_chat_outcome_provider)
                raise HTTPException(
                    status_code=429,
                    detail=f"Token rate limited. Retry after {wait_seconds:.1f}s",
                )

        # Hook: pre_compress
        _hook_biases = None
        # Hard per-message veto. Separate from ``_hook_biases`` because a bias is
        # a soft multiplier that several strategies clamp or ignore, so it cannot
        # express "leave this one alone".
        _hook_protect = None
        # Replay mode skips a hook that sets ``prefix_stable = False``.
        if self.config.hooks and not skipped_in_replay(self.config.hooks):
            from headroom.hooks import CompressContext, collect_protected

            _hook_ctx = CompressContext(model=model, provider="openai")
            _hook_stage = "pre_compress"
            try:
                messages = self.config.hooks.pre_compress(messages, _hook_ctx)
                _hook_stage = "compute_biases"
                _hook_biases = self.config.hooks.compute_biases(messages, _hook_ctx)
                _hook_stage = "protect_messages"
                _hook_protect = collect_protected(self.config.hooks, messages, _hook_ctx)
            except Exception as e:
                log_hook_failure(request_id, _hook_stage, self.config.hooks, e)

        # x-headroom-keep-last-turns: N — trim history before optimization.
        # Consumed here (after bypass check, after _strip_internal_headers)
        # so it never leaks upstream.  Fail-open: any malformed value is
        # silently ignored and the full message list is used instead.
        _klt_raw = request.headers.get("x-headroom-keep-last-turns", "").strip()
        if _klt_raw and not _bypass:
            try:
                _klt = int(_klt_raw)
                messages, _klt_dropped = apply_keep_last_turns(messages, _klt)
                if _klt_dropped:
                    logger.info(
                        "[%s] keep-last-turns=%d: dropped %d leading messages",
                        request_id,
                        _klt,
                        _klt_dropped,
                    )
            except ValueError:
                pass  # malformed value — never break the request

        # Optimization
        transforms_applied = []
        pipeline_timing: dict[str, float] = {}
        waste_signals_dict: dict[str, int] | None = None
        optimized_messages = messages
        optimized_tokens = original_tokens

        # Get prefix cache tracker for this session, resolved by conversation
        # lineage within the session id (#2085) so concurrent conversations
        # sharing a fallback id (same model + system prompt) do not thrash one
        # tracker's frozen-prefix state. Both the id and the lineage derive
        # from the SAME original client bytes — pre image compression and
        # pre_compress hook, both of which may rewrite history bytes
        # differently turn-to-turn (a turn-dependent rewrite of the leading
        # system text would rotate the id mid-conversation).
        openai_session_id = self.session_tracker_store.compute_session_id(
            request, model, original_client_messages
        )
        await bind_http_file_session(self, request)
        openai_prefix_tracker = self.session_tracker_store.resolve_tracker(
            openai_session_id,
            "openai",
            messages=original_client_messages,
            partition=tracker_partition,
        )

        # PR-A6 (P5-50, preps P0-6): session-sticky `OpenAI-Beta` merge.
        # Same pattern as anthropic.py — read client value, union with
        # session-seen tokens, update tracker. WS auto-injection of
        # `responses_websockets=2026-02-06` lives on the WS handler;
        # chat-completions has no Headroom-required tokens today, so the
        # merge effectively just makes the client value byte-stable
        # across turns.
        from headroom.proxy.helpers import (
            get_session_beta_tracker as _get_session_beta_tracker_chat,
        )
        from headroom.proxy.helpers import (
            log_beta_header_merge as _log_beta_header_merge_chat,
        )

        _client_openai_beta = headers.get("openai-beta")
        _client_openai_beta_count = (
            len([t for t in (_client_openai_beta or "").split(",") if t.strip()])
            if _client_openai_beta
            else 0
        )
        _sticky_openai_beta = _get_session_beta_tracker_chat().record_and_get_sticky_betas(
            provider="openai",
            session_id=openai_session_id,
            client_value=_client_openai_beta,
        )
        _sticky_openai_beta_count = (
            len([t for t in _sticky_openai_beta.split(",") if t.strip()])
            if _sticky_openai_beta
            else 0
        )
        if _sticky_openai_beta and _sticky_openai_beta != (_client_openai_beta or ""):
            headers["openai-beta"] = _sticky_openai_beta
        _log_beta_header_merge_chat(
            provider="openai",
            session_id=openai_session_id,
            client_betas_count=_client_openai_beta_count,
            sticky_betas_count=_sticky_openai_beta_count,
            headroom_added=[],
            request_id=request_id,
        )

        openai_frozen_count = openai_prefix_tracker.get_frozen_message_count()
        if is_cache_mode(self.config.mode):
            openai_frozen_count = OpenAIHandlerMixin._strict_previous_turn_frozen_count(
                messages,
                openai_frozen_count,
            )
        # Cold-prefix cache-miss hook, branch 2 (HEADROOM_COLD_RECOMPACT). When the
        # prompt cache has lapsed (idle past TTL → dead, nothing to bust), unfreeze the
        # whole prefix so the router recompacts it (cross-turn dedupe + superseded-read
        # drop + lossless folds) — the lever for encrypted-reasoning models (Codex)
        # whose reasoning we can't touch. Composes with branch 1 (plain-text reasoning
        # drop at PRE_SEND for Kimi/GLM). Token mode only; deterministic → cache-stable.
        if is_token_mode(self.config.mode) and os.environ.get(
            "HEADROOM_COLD_RECOMPACT", ""
        ).strip().lower() in ("1", "true", "yes"):
            from headroom.cache.ttl_observations import resolve_learned_ttl
            from headroom.transforms.cold_prefix import is_cold_prefix

            # OpenAI/Kimi don't expose their cache TTL, so use the offline-learned
            # value if available (else is_cold_prefix falls back to the static guess).
            _learned_ttl = resolve_learned_ttl("openai", model)
            if is_cold_prefix(openai_prefix_tracker, ttl_seconds=_learned_ttl):
                logger.info(
                    "[%s] cold-prefix recompaction: unfreezing prefix for "
                    "dedupe/superseded-read compaction",
                    request_id,
                )
                openai_frozen_count = 0

        # Provider-confirmed floor for the cross-turn overlay at the end of this
        # function. This is the count derived from OpenAI's own
        # `prompt_tokens_details.cached_tokens` (via the shared tracker),
        # snapshotted HERE rather than read at the call site: the token path's
        # `prepare_turn` below runs FREEZE_POLICY_REPLAYABLE, whose count is
        # `max(cache_count, explicit)` over the LOCAL byte-replay cache and can
        # therefore exceed what the provider actually confirmed. Replaying past
        # the confirmed point unconditionally would pin content the provider
        # never cached. A cold prefix zeroes this above, which collapses the
        # floor and lets every accumulated improvement land - same as Anthropic.
        _openai_confirmed_frozen = max(int(openai_frozen_count or 0), 0)

        _compression_failed = False
        original_messages = messages  # Preserve for 400-retry fallback
        # Cross-turn dedup rewrites repeated tool-output spans to bare
        # `[↑NL same as msg M]` in-context pointers. Those are recoverable only
        # where the model can resolve the reference; on the streaming chat path
        # the CCR retrieval tool cannot be injected (this path cannot intercept
        # tool calls) and OpenAI-compatible clients never show the model
        # numbered messages, so a folded pointer reads as deleted content and
        # models retry-loop on the "missing" output. Gate the fold on the same
        # recoverability predicate that gates CCR tool injection: the buffered
        # (non-streaming) chat path keeps dedup, the streaming path skips it.
        _dedup_pointers_recoverable = _should_inject_openai_chat_ccr_tool(
            ccr_inject_tool=self.config.ccr_inject_tool,
            stream=stream,
        )
        _decision = CompressionDecision.decide(
            headers=request.headers,
            config=self.config,
            usage_reporter=self.usage_reporter,
            messages=messages,
        )
        _decision.apply_to_tags(tags)
        if not _decision.should_compress:
            logger.info(
                f"[{request_id}] Compression skipped: reason={_decision.passthrough_reason}"
            )
        if _decision.should_compress:
            try:
                context_limit = resolve_context_limit(self.openai_provider, model, request.headers)

                # F2.1 c5/5: per-request CompressionPolicy. Hoisted out of
                # the is_token_mode branch so the else (non-token) branch
                # below can pass it through too. See the equivalent block
                # in handlers/anthropic.py.
                from headroom.transforms.compression_policy import resolve_policy

                compression_policy = resolve_policy(getattr(request.state, "auth_mode", None))

                if prefix_replay_enabled():
                    # Recompute the frozen prefix from the request instead of
                    # replaying a stored copy (headroom.cache.prefix_replay).
                    _replay_kwargs = {
                        "token_counter": tokenizer,
                        "model_limit": context_limit,
                        "prefix_replay_guaranteed": True,
                        "compression_policy": compression_policy,
                        "cross_turn_dedup_recoverable": _dedup_pointers_recoverable,
                        **proxy_pipeline_kwargs(self.config),
                    }
                    _replay_tenant = memo_tenant(tenant_key, headers)

                    def _replay_turn():  # noqa: ANN202 - (TransformResult, int)
                        res = replay_apply(
                            lambda msgs, frozen: self.openai_pipeline.apply(
                                messages=msgs,
                                model=model,
                                context=extract_user_query(msgs),
                                frozen_message_count=frozen,
                                biases=_hook_biases,
                                protect=_hook_protect,
                                **_replay_kwargs,
                            ),
                            messages,
                            tenant=_replay_tenant,
                            pipeline="openai",
                            model=model,
                            kwargs=_replay_kwargs,
                            # Hook input is per message; the memo key cannot see it.
                            use_memo=not (_hook_biases or _hook_protect),
                        )
                        # Counted here, off the event loop.
                        return res, tokenizer.count_messages(res.messages)

                    result, optimized_tokens = await self._run_compression_in_executor(
                        _replay_turn, timeout=COMPRESSION_TIMEOUT_SECONDS
                    )
                    optimized_messages = result.messages
                    transforms_applied = result.transforms_applied
                    pipeline_timing = result.timing
                elif is_token_mode(self.config.mode):
                    comp_cache = self._get_compression_cache(openai_session_id)
                    from headroom.cache.prefix_tracker import seed_restored_compression_cache

                    # Seeds the empty cache after a restart
                    # (HEADROOM_PREFIX_STATE_FILE); without it the freeze below
                    # freezes nothing.
                    seed_restored_compression_cache(openai_prefix_tracker, comp_cache)

                    if not is_cache_mode(self.config.mode):
                        # Token mode: shared engine, REPLAYABLE policy — its
                        # formula with no explicit pin is exactly this path's
                        # historical freeze (compute_frozen_count alone; the
                        # tracker count feeds cache mode below, never token
                        # mode). The engine also runs
                        # mark_stable_from_messages, which this path skipped:
                        # that marks tool_results INSIDE the frozen prefix as
                        # stable — redundant in the common case (an in-prefix
                        # tool_result is already stable via its cache entry)
                        # but it keeps `_stable_hashes` bookkeeping identical
                        # across all three paths, e.g. preserving stability
                        # across cache-entry LRU turnover. Note it can never
                        # mark the BOUNDARY tool_result that stopped the
                        # count (it sits outside messages[:frozen]) — the
                        # protection against re-compressing a passthrough
                        # boundary tool_result under rising context pressure
                        # is the router-level `_frozen_verdicts` pin, on every
                        # path, unchanged by this migration.
                        from headroom.proxy.session_engine import (
                            FREEZE_POLICY_REPLAYABLE,
                            prepare_turn,
                        )

                        _prep = prepare_turn(
                            comp_cache,
                            messages,
                            policy=FREEZE_POLICY_REPLAYABLE,
                        )
                        working_messages = _prep.pipeline_input
                        openai_frozen_count = _prep.frozen_message_count
                    else:
                        # Cache mode: Zone-1 swap only. The latest observation
                        # must stay mutable even when the compression cache
                        # has no entry for it yet (otherwise OpenAI-compatible
                        # tool-call clients freeze the entire conversation and
                        # report near-zero savings), so the freeze comes from
                        # the tracker (set above), never from the cache count.
                        working_messages = comp_cache.apply_cached(messages)

                    result = await self._run_compression_in_executor(
                        lambda: self.openai_pipeline.apply(
                            messages=working_messages,
                            model=model,
                            # original_tokens was counted with `tokenizer`; the
                            # pipeline's counts are compared with it (#5037).
                            token_counter=tokenizer,
                            model_limit=context_limit,
                            context=extract_user_query(working_messages),
                            frozen_message_count=(
                                OpenAIHandlerMixin._strict_previous_turn_frozen_count(
                                    working_messages,
                                    openai_frozen_count,
                                )
                                if is_cache_mode(self.config.mode)
                                else openai_frozen_count
                            ),
                            prefix_replay_guaranteed=True,
                            biases=_hook_biases,
                            protect=_hook_protect,
                            compression_policy=compression_policy,
                            cross_turn_dedup_recoverable=_dedup_pointers_recoverable,
                            # Thread the savings-profile knobs (e.g.
                            # HEADROOM_SAVINGS_PROFILE=agent-90) onto the live
                            # chat-completions path, matching handlers/
                            # anthropic.py and the dedicated OpenAI compress
                            # endpoint. Without this the profile's
                            # compress_user_messages/target_ratio/etc. were
                            # silently dropped here (#1534).
                            **proxy_pipeline_kwargs(self.config),
                        ),
                        timeout=COMPRESSION_TIMEOUT_SECONDS,
                    )

                    if result.messages != working_messages:
                        comp_cache.update_from_result(messages, result.messages)

                    # Always use pipeline result in token mode
                    optimized_messages = result.messages
                    transforms_applied = result.transforms_applied
                    pipeline_timing = result.timing
                    # Keep original_tokens as the REAL original (pre-Zone-1-swap)
                    # so tokens_saved captures both Zone 1 + Zone 2 savings.
                    optimized_tokens = result.tokens_after
                else:
                    apply_frozen_count = (
                        OpenAIHandlerMixin._strict_previous_turn_frozen_count(
                            messages,
                            openai_frozen_count,
                        )
                        if is_cache_mode(self.config.mode)
                        else openai_frozen_count
                    )
                    result = await self._run_compression_in_executor(
                        lambda: self.openai_pipeline.apply(
                            messages=messages,
                            model=model,
                            token_counter=tokenizer,
                            model_limit=context_limit,
                            context=extract_user_query(messages),
                            frozen_message_count=apply_frozen_count,
                            prefix_replay_guaranteed=True,
                            biases=_hook_biases,
                            protect=_hook_protect,
                            compression_policy=compression_policy,
                            cross_turn_dedup_recoverable=_dedup_pointers_recoverable,
                            # Same savings-profile threading as the token-mode
                            # branch above — the non-token chat path must honor
                            # the configured profile too (#1534).
                            **proxy_pipeline_kwargs(self.config),
                        ),
                        timeout=COMPRESSION_TIMEOUT_SECONDS,
                    )

                    if result.messages != messages:
                        optimized_messages = result.messages
                        transforms_applied = result.transforms_applied
                        pipeline_timing = result.timing
                        original_tokens = result.tokens_before
                        optimized_tokens = result.tokens_after

                if result.waste_signals:
                    waste_signals_dict = result.waste_signals.to_dict()
            except Exception as e:
                # Include type so TimeoutError vs other failures is distinguishable
                # in bug reports — str(asyncio.TimeoutError()) is empty otherwise.
                logger.warning(
                    f"[{request_id}] Optimization failed: {type(e).__name__}: {e} "
                    f"(request forwarded unoptimized)",
                    exc_info=True,
                )
                # Flag compression failure for observability
                _compression_failed = True

        # Cache-safety (ALL modes): forward the previously-cached (compressed)
        # prefix byte-identical, so freezing can't bust the prompt cache. See the
        # matching guard in the Anthropic handler for the full rationale. Append-
        # only-guarded and idempotent (cache mode already replays). Shared
        # implementation: session_engine.finalize_turn.
        from headroom.proxy.session_engine import finalize_turn

        _final = finalize_turn(
            optimized_messages,
            original_client_messages,
            openai_prefix_tracker.get_last_original_messages(),
            openai_prefix_tracker.get_last_forwarded_messages(),
            count_tokens=tokenizer.count_messages,
            # Same reasoning as the Anthropic call site: inside the
            # provider-confirmed prefix the replay source IS what OpenAI
            # hashed, so declining a byte-larger replay there re-forwards
            # recompressed history and busts the prompt cache from the first
            # changed byte. Beyond the floor the size bound still arbitrates.
            # Exposure here is narrower than Anthropic's - the token path's
            # REPLAYABLE freeze already stops most recompression of
            # already-forwarded messages - but it is not zero: an entry
            # evicted from the local byte-replay cache falls out of that
            # freeze and can be recompressed, and cache mode freezes from the
            # tracker only.
            confirmed_frozen_count=_openai_confirmed_frozen,
        )
        if _final.replayed:
            optimized_messages = _final.messages
            if _final.tokens is not None:
                optimized_tokens = _final.tokens

        # Guard: if "optimization" inflated tokens, revert to originals.
        # NEVER after the overlay replayed (same exemption as the Anthropic
        # handler): the replayed prefix is the exact bytes the provider
        # cached, and reverting to raw originals re-forwards the uncompressed
        # prefix — trading a 90% read discount for a full cache re-write. The
        # nominal "inflation" there is an artifact of comparing the cached
        # (compressed) forwarding against the raw original count. Nor in replay
        # mode: earlier tails are recomputed compressed every turn, so raw
        # originals would differ from what the provider cached.
        if (
            optimized_tokens > original_tokens
            and not _final.replayed
            and not prefix_replay_enabled()
        ):
            logger.warning(
                f"[{request_id}] Optimization inflated tokens "
                f"({original_tokens} -> {optimized_tokens}), reverting to original messages"
            )
            optimized_messages = original_messages
            optimized_tokens = original_tokens
            transforms_applied = []

        tokens_saved = original_tokens - optimized_tokens
        optimization_latency = (time.time() - start_time) * 1000

        routing_markers = summarize_routing_markers(transforms_applied)
        if routing_markers:
            routed_event = self.pipeline_extensions.emit(
                PipelineStage.INPUT_ROUTED,
                operation="proxy.request",
                request_id=request_id,
                provider="openai",
                model=model,
                messages=optimized_messages,
                metadata={
                    "routing_markers": routing_markers,
                    "transforms_applied": transforms_applied,
                },
            )
            if routed_event.messages is not None:
                optimized_messages = routed_event.messages
                optimized_tokens = tokenizer.count_messages(optimized_messages)
                tokens_saved = original_tokens - optimized_tokens

        compressed_event = self.pipeline_extensions.emit(
            PipelineStage.INPUT_COMPRESSED,
            operation="proxy.request",
            request_id=request_id,
            provider="openai",
            model=model,
            messages=optimized_messages,
            metadata={
                "tokens_before": original_tokens,
                "tokens_after": optimized_tokens,
                "transforms_applied": transforms_applied,
                # Read-only reference for recording extensions (probe
                # recorder); extensions must not mutate it.
                "original_messages": original_messages,
            },
        )
        if compressed_event.messages is not None:
            optimized_messages = compressed_event.messages
            optimized_tokens = tokenizer.count_messages(optimized_messages)
            tokens_saved = original_tokens - optimized_tokens

        # Hook: post_compress
        if self.config.hooks and tokens_saved > 0:
            from headroom.hooks import CompressEvent

            try:
                self.config.hooks.post_compress(
                    CompressEvent(
                        tokens_before=original_tokens,
                        tokens_after=optimized_tokens,
                        tokens_saved=tokens_saved,
                        compression_ratio=tokens_saved / original_tokens
                        if original_tokens > 0
                        else 0,
                        transforms_applied=transforms_applied,
                        model=model,
                        provider="openai",
                    )
                )
            except Exception as e:
                log_hook_failure(request_id, "post_compress", self.config.hooks, e)

        # CCR Tool Injection: Inject retrieval tool if compression occurred
        # OR if this session has previously done CCR (PR-B7 sticky-on).
        # See `headroom/proxy/handlers/anthropic.py` and PR-B7 plan
        # `REALIGNMENT/04-phase-B-live-zone.md` for the rationale: once a
        # session has done CCR, the `headroom_retrieve` tool stays
        # registered for every subsequent turn so the prompt cache
        # anchored on the previous turn's tool list never busts.
        tools = body.get("tools")
        _original_tools = tools  # Preserve for diagnostic / future retry
        # Decided before injection: a turn that can buffer can answer the tool,
        # so it may carry it even though the client asked for a stream. Whether
        # it actually buffers is settled at dispatch, from the final body.
        from headroom.proxy.route_advice import resolver_for

        _ccr_handler = getattr(self, "ccr_response_handler", None)
        # Both uses are streaming turns, answered in continuation rounds: with
        # no rounds allowed the handler cannot answer the tool.
        _chat_ccr_handler_enabled = bool(
            _ccr_handler
            and getattr(_ccr_handler.config, "enabled", True)
            and getattr(_ccr_handler.config, "max_retrieval_rounds", 0) > 0
        )
        # Ask the resolver, not the advice: advice it ignores (a Copilot
        # upstream) leaves this request on the direct path.
        _chat_routed_to_backend = (
            resolver_for(self).for_request(
                request, native_providers=("openai",), upstream_url=upstream_base_url
            )
            is not None
        )
        chat_stream_retrieval_eligible = _can_serve_openai_chat_stream_retrieval(
            body=body,
            ccr_response_handler_enabled=_chat_ccr_handler_enabled,
            ccr_inject_tool=self.config.ccr_inject_tool,
            routed_to_backend=_chat_routed_to_backend,
        )
        chat_stream_ccr_eligible = _is_openai_chat_stream_ccr_eligible(
            body=body,
            enabled=self.config.ccr_buffered_chat_streaming,
            ccr_response_handler_enabled=_chat_ccr_handler_enabled,
            ccr_inject_tool=self.config.ccr_inject_tool,
            routed_to_backend=_chat_routed_to_backend,
            upstream_base_url=upstream_base_url,
        )
        can_inject_ccr_tool = _should_inject_openai_chat_ccr_tool(
            ccr_inject_tool=self.config.ccr_inject_tool,
            stream=stream,
            stream_eligible=chat_stream_retrieval_eligible,
        )
        ccr_tool_injected = False
        if (
            self.config.ccr_inject_tool or self.config.ccr_inject_system_instructions
        ) and not _bypass:
            injector = CCRToolInjector(
                provider="openai",
                inject_tool=False,  # routed through sticky helper below
                inject_system_instructions=(
                    self.config.ccr_inject_system_instructions
                    and (not stream or chat_stream_retrieval_eligible)
                ),
            )
            injector.scan_for_markers(optimized_messages)
            # Shape-only scanning also matches markers from other context
            # tools; drop hashes this proxy never actually stored before
            # they can drive tool injection (issue #2836). Off the event loop:
            # a store miss indexes the whole request's history.
            await asyncio.to_thread(
                injector.verify_ownership, history=HistoryIndex(original_client_messages)
            )
            # The instructions list this request's retrieval hashes, so a new
            # hash rewrites the system message; replay sends no frozen copy
            # back over it, so keep them out and leave the tool markers.
            if (
                self.config.ccr_inject_system_instructions
                and (not stream or chat_stream_retrieval_eligible)
                and injector.has_compressed_content
                and not prefix_replay_enabled()
            ):
                optimized_messages = injector.inject_into_system_message(
                    optimized_messages, tools=tools
                )

            if can_inject_ccr_tool:
                from headroom.proxy.helpers import (
                    apply_session_sticky_ccr_tool,
                    has_new_ccr_markers,
                    history_references_ccr_tool,
                )

                # #1850: markers replayed from overlay_cached_prefix are
                # historical; only markers NEW this turn should drive injection,
                # else we re-inject the tool every frozen turn and bust the
                # *tools* cache segment (undoing the overlay's messages-prefix
                # cache-safety).
                has_new_compressed_content = has_new_ccr_markers(
                    current_detected_hashes=injector.detected_hashes,
                    previous_forwarded_messages=openai_prefix_tracker.get_last_forwarded_messages(),
                    provider="openai",
                )
                tools, ccr_tool_injected = apply_session_sticky_ccr_tool(
                    provider="openai",
                    session_id=openai_session_id,
                    request_id=request_id,
                    existing_tools=tools,
                    has_compressed_content_this_turn=has_new_compressed_content,
                    history_has_ccr_reference=history_references_ccr_tool(optimized_messages),
                    # Same rule as the Anthropic handler: only pre-arm the tool
                    # for a request that can actually compress.
                    allow_eager=bool(self.config.optimize) and not _bypass,
                )
                if ccr_tool_injected:
                    logger.debug(
                        f"[{request_id}] CCR: tool registered (session={openai_session_id}, "
                        f"compressed_this_turn={injector.has_compressed_content}, "
                        f"hashes_seen={len(injector.detected_hashes)})"
                    )

        # Replay mode already sent every earlier tail as it was first sent;
        # restoring the client's originals here would undo that.
        if is_cache_mode(self.config.mode) and not prefix_replay_enabled():
            optimized_messages, restored_count = self._restore_frozen_prefix(
                original_client_messages,
                optimized_messages,
                frozen_message_count=openai_frozen_count,
            )
            if restored_count > 0:
                logger.info(
                    f"[{request_id}] Restored {restored_count} frozen prefix message(s) "
                    "to preserve cache stability (openai)"
                )
            # The restore writes raw client originals, but the provider cached
            # what we forwarded last turn. Replay that over the restored result;
            # the overlay's own checks keep the originals wherever replay is not
            # provably safe. Token counts are recomputed from the final body below.
            optimized_messages = finalize_turn(
                optimized_messages,
                original_client_messages,
                openai_prefix_tracker.get_last_original_messages(),
                openai_prefix_tracker.get_last_forwarded_messages(),
                confirmed_frozen_count=_openai_confirmed_frozen,
            ).messages

        # Both replays above forward earlier turns' messages byte-identical,
        # including the cache_control each carried back then. Chat Completions
        # clients mark the message dict, an assistant's tool_calls and content
        # blocks, so without this the markers accumulate turn over turn and an
        # Anthropic-backed gateway rejects the request (more than four
        # breakpoints). Only the markers move; every other byte stays replayed.
        from headroom.cache.prefix_tracker import mirror_client_message_cache_control

        optimized_messages = mirror_client_message_cache_control(
            optimized_messages, original_client_messages
        )
        if not _bypass and not retrieval_tool_offered(tools, body.get("tool_choice")):
            optimized_messages = restore_unredeemable_markers(
                optimized_messages,
                original_client_messages,
                endpoint="/v1/chat/completions",
                request_id=request_id,
            )

        from headroom.proxy.helpers import enforce_cache_breakpoint_budget

        # Bypass (x-headroom-bypass: true, _bypass computed at ~L3458) opts out
        # of ALL compression: never mutate those requests here.
        # client_messages=None: passing the client list runs
        # normalize_message_cache_control, whose block-level legacy fallback can
        # add a marker to a list-content user message on chat requests and then
        # cost a real system marker. Without it only the oldest-first drop runs
        # — stale replayed markers are oldest, so they go first.
        if not _bypass:
            _, optimized_messages, tools, _ = enforce_cache_breakpoint_budget(
                None,
                optimized_messages,
                tools,
                client_messages=None,
                request_id=request_id,
            )

        # Memory: inject context and tools for OpenAI requests.
        #
        # PR-A3 follow-up to A2: memory context now routes exclusively to
        # the live-zone tail (latest user message), never via a system-level
        # prepend. The cache hot zone (system messages) is sacrosanct —
        # invariant I2. See REALIGNMENT/03-phase-A-lockdown.md PR-A3.
        memory_context_injected = False
        memory_injected_text: InjectedMemory | str | None = None
        memory_tools_injected = False
        # Memory tools this proxy injected and runs itself; every other call,
        # memory-named or not, goes back to the client.
        server_memory_tool_names: frozenset[str] = frozenset()
        if memory_decision.inject:
            # Memory-handler is guaranteed present when inject=True.
            # Timeout-wrap (matches Anthropic /v1/messages and
            # /v1/responses) — pre-PR-this site was the only chat
            # path without one.
            try:
                if self.memory_handler.config.inject_context and is_cache_mode(
                    getattr(getattr(self, "config", None), "mode", "token")
                ):
                    from headroom.proxy.helpers import log_memory_injection

                    tags["memory_skip_reason"] = "cache_mode"
                    log_memory_injection(
                        request_id=request_id,
                        session_id=None,
                        decision="skipped_cache_mode",
                        bytes_injected=0,
                        query=extract_user_query(optimized_messages) or "",
                        tags=tags,
                    )
                elif self.memory_handler.config.inject_context and not (
                    optimized_messages
                    and isinstance(optimized_messages[-1], dict)
                    and optimized_messages[-1].get("role") == "user"
                ):
                    # Live-zone tail only (#4419): when the request ends with
                    # assistant tool calls and tool results, the latest user
                    # message is an older turn the provider has already
                    # cached. Skip the search, so nothing is retrieved, marked
                    # as accessed, or appended inside a cached prefix.
                    from headroom.proxy.helpers import log_memory_injection

                    log_memory_injection(
                        request_id=request_id,
                        session_id=None,
                        decision="no_eligible_user_message",
                        bytes_injected=0,
                        query=None,
                    )
                elif self.memory_handler.config.inject_context:
                    memory_context = await asyncio.wait_for(
                        self.memory_handler.search_and_format_context(
                            memory_user_id,
                            optimized_messages,
                            request_context=memory_request_ctx,
                            query=MemoryQuery.from_messages(optimized_messages),
                        ),
                        timeout=(self.config.anthropic_pre_upstream_memory_context_timeout_seconds),
                    )
                    if memory_context:
                        from headroom.proxy.helpers import (
                            append_text_to_latest_user_chat_message,
                            get_memory_injection_mode,
                            log_memory_injection,
                        )

                        injection_mode = get_memory_injection_mode()
                        if injection_mode == "disabled":
                            log_memory_injection(
                                request_id=request_id,
                                session_id=None,
                                decision="skipped_disabled",
                                bytes_injected=0,
                                query=None,
                            )
                        else:
                            previous_messages = optimized_messages
                            new_messages, bytes_appended = append_text_to_latest_user_chat_message(
                                previous_messages, memory_context
                            )
                            if bytes_appended > 0:
                                optimized_messages = new_messages
                                memory_context_injected = True
                                memory_injected_text = capture_injected_memory(
                                    previous_messages, new_messages, memory_context
                                )
                                log_memory_injection(
                                    request_id=request_id,
                                    session_id=None,
                                    decision="injected_live_zone_tail_chat",
                                    bytes_injected=bytes_appended,
                                    query=None,
                                    tags=tags,
                                )
                                logger.info(
                                    f"[{request_id}] Memory: Injected {bytes_appended} chars "
                                    f"into latest user message tail for user {memory_user_id}"
                                )
                            else:
                                log_memory_injection(
                                    request_id=request_id,
                                    session_id=None,
                                    decision="no_eligible_user_message",
                                    bytes_injected=0,
                                    query=None,
                                )

                # Inject memory tools — PR-A7 (P0-6) routes through
                # `apply_session_sticky_memory_tools` so byte-stable across turns.
                from headroom.proxy.helpers import (
                    apply_session_sticky_memory_tools as _apply_sticky_mem_tools,
                )

                # Only the Anthropic stream path executes memory tool calls
                # (streaming.py `memory_enabled`). Skip the whole call on a
                # streamed turn: the sticky replay would re-add golden tools.
                if not stream:
                    memory_tool_defs = (
                        self.memory_handler.compute_memory_tool_definitions("openai")
                        if self.memory_handler.config.inject_tools
                        else []
                    )
                    tools, mem_tools_injected = _apply_sticky_mem_tools(
                        provider="openai",
                        session_id=openai_session_id,
                        request_id=request_id,
                        existing_tools=tools,
                        memory_tools_to_inject=memory_tool_defs,
                        inject_this_turn=bool(self.memory_handler.config.inject_tools),
                        client_declared_tools=bool(_original_tools),
                    )
                    if mem_tools_injected:
                        from headroom.proxy.memory_handler import (
                            server_memory_tool_names as _server_memory_tool_names,
                        )

                        memory_tools_injected = True
                        server_memory_tool_names = _server_memory_tool_names(tools, _original_tools)
                        logger.info(f"[{request_id}] Memory: Injected memory tools (openai)")
            except Exception as e:
                logger.warning(f"[{request_id}] Memory injection failed: {e!r}")

        if memory_context_injected or memory_tools_injected:
            remembered_event = self.pipeline_extensions.emit(
                PipelineStage.INPUT_REMEMBERED,
                operation="proxy.request",
                request_id=request_id,
                provider="openai",
                model=model,
                messages=optimized_messages,
                tools=tools,
                metadata={
                    "memory_context_injected": memory_context_injected,
                    "memory_tools_injected": memory_tools_injected,
                },
            )
            if remembered_event.messages is not None:
                optimized_messages = remembered_event.messages
            if remembered_event.tools is not None:
                tools = remembered_event.tools

        tool_tokens_before_compaction = 0
        tool_tokens_after_compaction = 0
        if _decision.should_compress and not _bypass and tools is not None:
            try:
                compacted_tool_payload, tools_modified, _, _ = _compact_openai_responses_tools(
                    {"tools": tools}
                )
                if tools_modified and compacted_tool_payload.get("tools") is not None:
                    tool_tokens_before_compaction = tokenizer.count_text(_json_debug_dumps(tools))
                    tools = compacted_tool_payload["tools"]
                    if "openai:chat:tool_schema_compaction" not in transforms_applied:
                        transforms_applied.append("openai:chat:tool_schema_compaction")
            except Exception as e:
                logger.debug(f"[{request_id}] tool schema compaction failed: {e}")

            # Layer 2: tool description truncation (opt-in via
            # HEADROOM_TOOL_DESC_MAX_CHARS). The Anthropic and Responses handlers
            # both ran this pass; chat-completions never did, so the env var was a
            # silent no-op for every chat client (opencode, Cline, Aider, Roo,
            # LiteLLM-routed). Tool descriptions live on the tools array, which the
            # message pipeline never sees, so nothing else was covering them.
            # `compact_tool_descriptions` walks both the nested chat shape
            # ({"function": {"description": ...}}) and the flat Responses shape.
            try:
                from headroom.proxy.tool_schema_compaction import (
                    compact_tool_descriptions,
                    tool_desc_max_chars,
                )

                _desc_max = tool_desc_max_chars()
                if _desc_max > 0:
                    _desc_payload, _desc_modified, _desc_before, _desc_after = (
                        compact_tool_descriptions({"tools": tools}, _desc_max)
                    )
                    if _desc_modified and _desc_payload.get("tools") is not None:
                        # Seed "before" only if schema compaction above didn't; the
                        # two passes chain, so "after" must track the latest tools.
                        if not tool_tokens_before_compaction:
                            tool_tokens_before_compaction = tokenizer.count_text(
                                _json_debug_dumps(tools)
                            )
                        tools = _desc_payload["tools"]
                        transforms_applied.append("openai:chat:tool_desc_compaction")
                        logger.debug(
                            "[%s] tool description compaction: %d -> %d bytes "
                            "(%.0f%% saved, max_chars=%d)",
                            request_id,
                            _desc_before,
                            _desc_after,
                            (1 - _desc_after / max(_desc_before, 1)) * 100,
                            _desc_max,
                        )
            except Exception as e:
                logger.debug(f"[{request_id}] tool desc compaction failed: {e}")

        body["messages"] = optimized_messages
        if tools or _original_tools is not None:
            body["tools"] = tools

        # Reasoning compaction (HEADROOM_THINKING_COMPACT, off by default). Unlike
        # Anthropic/OpenAI (encrypted reasoning handles, nothing to compress),
        # Kimi/GLM/DeepSeek-R1 resend reasoning as PLAIN TEXT billed as input (Kimi
        # K2.7: ~1,558 tok/block, kept every turn) — so Kompress can actually shrink
        # it. Shape-driven: compacts the `reasoning_content` field (Kimi) and inline
        # `<think>…</think>` (GLM/DeepSeek); no-ops when neither is present (OpenAI's
        # own encrypted models). Deterministic → forwarded prefix stays cache-stable;
        # keep_last_turns protects the active reasoning. Never breaks the request.
        # Not in replay mode: its cold-turn drop floor is session state.
        if not prefix_replay_enabled() and os.environ.get(
            "HEADROOM_THINKING_COMPACT", ""
        ).strip().lower() in ("1", "true", "yes"):
            try:
                from headroom.cache.ttl_observations import resolve_learned_ttl
                from headroom.transforms.cold_prefix import is_cold_prefix
                from headroom.transforms.compression_units import find_content_router
                from headroom.transforms.thinking_compactor import (
                    compact_reasoning_openai_chat,
                )

                # Cold-prefix cache-miss hook: on a warm turn Kompress the reasoning
                # (deterministic → cache-stable); on a COLD turn (idle past provider
                # TTL, cache dead) DROP it outright — the full block, safe because the
                # cold turn re-caches from scratch. See cold_prefix / thinking_compactor.
                # Uses the offline-learned TTL (Kimi/OpenAI don't expose it).
                _rc_cold = is_cold_prefix(
                    openai_prefix_tracker, ttl_seconds=resolve_learned_ttl("openai", model)
                )
                _rc_router = find_content_router(self.openai_pipeline)
                _rc_kompress = (
                    (_rc_router._get_remote_kompress() or _rc_router._get_kompress())
                    if _rc_router is not None and _rc_router.config.enable_kompress
                    else None
                )
                # Sticky drop floor: turns dropped on a prior cold turn must stay
                # dropped on the next warm turn, or the prefix no longer matches
                # the cached cold-turn prefix and the cache misses (#4548).
                _rc_drop_upto = (
                    openai_prefix_tracker.request_reasoning_drop_floor()
                    if openai_prefix_tracker is not None
                    else 0
                )
                # Drop needs no compressor; Kompress (warm) does. Sticky drop needs
                # neither — it just re-applies a previously-dropped shape.
                if _rc_kompress is not None or _rc_cold or _rc_drop_upto:
                    _rc_keep = int(os.environ.get("HEADROOM_THINKING_COMPACT_KEEP_LAST", "1"))
                    optimized_messages, _rc_stats = compact_reasoning_openai_chat(
                        optimized_messages,
                        kompress=_rc_kompress,
                        keep_last_turns=_rc_keep,
                        drop=_rc_cold,
                        drop_first_turns=_rc_drop_upto,
                    )
                    body["messages"] = optimized_messages
                    # On a cold turn drop=True drops every non-kept prior turn, so
                    # record that count as the new sticky floor for the next warm
                    # turn. Never shrink it — a later cold turn can only drop more.
                    # Keep the increase on this request's resolved state so response
                    # recording persists it without adopting a sibling fork's floor.
                    if _rc_cold and openai_prefix_tracker is not None:
                        openai_prefix_tracker.raise_reasoning_drop_floor(
                            max(_rc_drop_upto, _rc_stats.get("dropped_upto", 0))
                        )
                    if _rc_stats["turns_compacted"]:
                        transforms_applied.append(
                            f"openai:reasoning_{'drop' if _rc_cold else 'compact'}:{_rc_stats['turns_compacted']}"
                        )
                        logger.info(
                            "[%s] reasoning %s: %d turns, %d blocks, %d->%d words (cold=%s)",
                            request_id,
                            "drop" if _rc_cold else "compact",
                            _rc_stats["turns_compacted"],
                            _rc_stats["blocks"],
                            _rc_stats["words_before"],
                            _rc_stats["words_after"],
                            _rc_cold,
                        )
            except Exception as _rc_exc:  # never break the request on compaction
                logger.warning("[%s] reasoning compaction skipped: %s", request_id, _rc_exc)

        presend_event = self.pipeline_extensions.emit(
            PipelineStage.PRE_SEND,
            operation="proxy.request",
            request_id=request_id,
            provider="openai",
            model=model,
            messages=optimized_messages,
            tools=tools,
            headers=headers,
            metadata={"path": handler_path, "stream": stream},
        )
        if presend_event.messages is not None:
            optimized_messages = presend_event.messages
            body["messages"] = optimized_messages
        if presend_event.tools or _original_tools is not None:
            tools = presend_event.tools
            body["tools"] = tools
        if presend_event.headers is not None:
            headers = presend_event.headers
        # Consistency: recount BOTH endpoints with the provider tokenizer. An upstream
        # branch may have left original_tokens in the pipeline's char-estimator scale
        # (result.tokens_before), which mismatches optimized_tokens (provider tokenizer)
        # and yields impossible tok_after>tok_before. Recount original from the
        # pre-compression snapshot so the message delta is on one scale.
        # Off the event loop (#2810): see the matching note in the Anthropic handler.
        original_tokens = await asyncio.to_thread(
            tokenizer.count_messages, original_client_messages
        )
        optimized_tokens = await asyncio.to_thread(tokenizer.count_messages, body["messages"])
        if tool_tokens_before_compaction > 0:
            try:
                tool_tokens_after_compaction = tokenizer.count_text(_json_debug_dumps(tools))
            except Exception:
                tool_tokens_after_compaction = tool_tokens_before_compaction
        if 0 < tool_tokens_after_compaction < tool_tokens_before_compaction:
            original_tokens += tool_tokens_before_compaction
            optimized_tokens += tool_tokens_after_compaction
        tokens_saved = max(0, original_tokens - optimized_tokens)

        # Turn hooks (opt-in extensions): a registered hook may rewrite the
        # outbound tools/messages before we send. on_response re-drive (below, in
        # the buffered response path) can't run on a stream, but on_request folds
        # can — so on streaming we run only stream-safe (fold-only) hooks, and
        # buffered runs all of them. Gated on the registry so it's a no-op when
        # none are registered; the net tool-schema token delta is recorded as a
        # saving.
        from headroom.proxy.turn_hooks import (
            TurnContext,
            accounting_call,
            registered_turn_hooks,
            run_request_hooks,
        )

        _th_ctx: TurnContext | None = None
        _th_raw_saved = None
        _th_conversation = conversation_from(
            "headroom-session", request.headers.get("x-headroom-session-id")
        )
        if registered_turn_hooks():
            _th_tools_before = body.get("tools")

            def _th_count_tools(value: Any) -> int:
                return tokenizer.count_text(json.dumps(value, default=str)) if value else 0

            # Loading is unreadable here: a tool a hook un-defers is charged
            # (hook_tool_counts), as the hook ledger does.
            _th_tools_snapshot = accounting_call(
                tools_before_hook, _th_tools_before, None, _th_count_tools, tags
            )
            _th_ctx = TurnContext(
                provider="openai",
                model=str(model),
                messages=body["messages"],
                tools=_th_tools_before,
                config=self.config,
                tags=tags,
                count_messages=tokenizer.count_messages,
                count_tools=_th_count_tools,
                conversation=_th_conversation,
            )
            # Snapshot messages BEFORE the hook (same tokenizer) so we can tell whether
            # the hook itself folded — comparing against optimized_tokens instead
            # conflates a real fold with a cross-estimator scale delta.
            try:
                _th_msg_before: int | None = tokenizer.count_messages(body["messages"])
            except Exception:
                _th_msg_before = None
            run_request_hooks(_th_ctx, stream_safe_only=stream)
            _th_tool_counts = (
                accounting_call(
                    hook_tool_counts, _th_tools_snapshot, _th_ctx.tools, None, _th_count_tools
                )
                if _th_tools_snapshot is not None
                else None
            )
            _th_tok_before, _th_tok_after = _th_tool_counts or (0, 0)
            # A hook may either replace ctx.messages/ctx.tools or mutate them in
            # place (the contract allows both). Use object identity only to decide
            # whether body needs reassignment; measure the saving from the FINAL
            # tools object regardless, so an in-place shrink is still counted.
            if _th_ctx.messages is not body["messages"]:
                optimized_messages = _th_ctx.messages
                body["messages"] = optimized_messages
            if _th_ctx.tools is not _th_tools_before:
                tools = _th_ctx.tools
                body["tools"] = tools
            # Recount messages after the hook (it may fold in place), preserving the
            # tool-schema delta already folded into the headline above and keeping the
            # scale consistent with original_tokens (both provider tokenizer).
            try:
                _th_msg_after = tokenizer.count_messages(body["messages"])
                optimized_tokens = _th_msg_after
                if 0 < tool_tokens_after_compaction < tool_tokens_before_compaction:
                    optimized_tokens += tool_tokens_after_compaction
                # A tool the hook added is sent too: it reduces the saving.
                optimized_tokens += max(0, _th_tok_after - _th_tok_before)
                _th_raw_saved: int | None = original_tokens - optimized_tokens
                tokens_saved = max(0, _th_raw_saved)
                # Attribute to the hook ONLY when the hook itself reduced tokens.
                if _th_msg_before is not None and _th_msg_after < _th_msg_before:
                    transforms_applied.append("turn_hook")
            except Exception:
                logger.debug("turn-hook token re-count skipped", exc_info=True)
            _th_saved = max(0, _th_tok_before - _th_tok_after)
            if _th_saved > 0:
                tags["turn_hook_tools_saved_tokens"] = (
                    int(tags.get("turn_hook_tools_saved_tokens", 0) or 0) + _th_saved
                )
                transforms_applied.append(f"turn_hook:tools:{_th_saved}tok")
            # Signed, then clamped once: message text a hook added offsets the
            # tool definitions it removed.
            if _th_raw_saved is not None:
                tokens_saved = net_hook_tool_saving(_th_raw_saved, tags, _th_saved)

        # The client re-sends the raw transcript every turn, so this diff is
        # the conversation's running total: the funnel prices only its growth as
        # fresh input.
        _savings_key = getattr(openai_prefix_tracker, "savings_key", None)
        chat_conversation_key = (
            f"openai-chat:{_savings_key}" if isinstance(_savings_key, str) else None
        )
        # None on a turn that was not compressed, so it does not reset the total.
        chat_conversation_saved = (
            max(0, original_tokens - optimized_tokens) if _decision.should_compress else None
        )

        # Compatibility shim: GPT-5 / o-series chat models REJECT the legacy
        # `max_tokens` ("Unsupported parameter … Use 'max_completion_tokens'
        # instead"); gpt-4o/4.1 accept `max_completion_tokens` too. openai-
        # compatible clients (opencode, older SDKs) still send `max_tokens`, so
        # translate it here — the proxy already owns the outbound body — and
        # those requests work unchanged. No-op when the caller already set
        # `max_completion_tokens`.
        # Resolved without `body=` so nothing is rewritten yet -- we only need
        # to know WHICH backend will serve this request, because a translating
        # one owns the max_tokens spelling. Cached, so the dispatch-site call
        # below is a dict lookup.
        from headroom.proxy.route_advice import resolver_for

        _normalize_openai_max_tokens(
            body,
            backend_owns_translation=resolver_for(self).for_request(
                request, native_providers=("openai",), upstream_url=upstream_base_url
            )
            is not None,
        )

        # Output shaping (opt-in via HEADROOM_OUTPUT_SHAPER): verbosity steering
        # on the chat system message. Runs after every other body mutation so the
        # turn classifier sees the final messages, and respects the same bypass
        # as compression. OpenAI-compatible clients that route through
        # /v1/chat/completions (GitHub Copilot CLI, opencode, older SDKs) never
        # reached the shaper before, so they saw zero output savings (#2302).
        # Mutating `body` in place is sufficient here — the outbound request
        # serializes `body` fresh, so no body-mutation tracker is needed.
        if not _bypass:
            from headroom.proxy.output_savings import (
                assign_arm,
                conversation_key_from_body,
                conversation_label,
                stratum_key,
                stratum_label,
            )
            from headroom.proxy.output_shaper import (
                OutputShaperSettings,
                classify_turn,
                output_holdout_fraction,
                resolve_verbosity_level,
                shape_openai_chat_request,
            )

            _shaper_settings = OutputShaperSettings.from_env(
                enabled=(shaper_enabled_for(getattr(self, "config", None))),
                steering_enabled=steering_allowed_for(getattr(self, "config", None)),
            )
            if _shaper_settings.enabled:
                # Conversation-stable holdout: a whole conversation is treatment
                # or control, which keeps the A/B comparison clean and the
                # provider prefix cache stable (the steering block never flips
                # mid-conversation).
                _conversation = conversation_key_from_body(body)
                _arm = assign_arm(_conversation, output_holdout_fraction())
                _turn_kind = classify_turn(body.get("messages", [])).value
                _stratum = stratum_key(
                    turn_kind=_turn_kind,
                    input_tokens=original_tokens,
                    model=model,
                    has_tools=bool(body.get("tools")),
                )
                # Carry (arm, stratum) on the transforms channel so the outcome
                # funnel feeds the output-savings ledger from the chat path too,
                # plus the conversation the arm was actually assigned to.
                transforms_applied.append(stratum_label(_arm, _stratum))
                transforms_applied.append(conversation_label(_conversation))
                if _arm == "treatment":
                    _level, _src = resolve_verbosity_level(_shaper_settings)
                    _shape_result = shape_openai_chat_request(
                        body, _shaper_settings, level_override=_level
                    )
                    if _shape_result.changed:
                        transforms_applied.extend(_shape_result.labels or [])
                        logger.info(
                            f"[{request_id}] OutputShaper(chat, L{_level}/{_src}): "
                            f"{_shape_result.labels}"
                        )

        # Route through LiteLLM/any-llm backend if configured -- or through a
        # per-request one an extension asked for (see proxy/route_advice.py).
        # anthropic is NOT native to this OpenAI-shape handler, so cross-family
        # advice (e.g. Codex routed to a Claude model) resolves to a translating
        # litellm backend; same-family (openai) advice still resolves to
        # `self.anthropic_backend`, unchanged.
        request_backend = resolver_for(self).for_request(
            request, body=body, native_providers=("openai",), upstream_url=upstream_base_url
        )
        if request_backend is not None:
            try:
                if stream:
                    self.pipeline_extensions.emit(
                        PipelineStage.POST_SEND,
                        operation="proxy.request",
                        request_id=request_id,
                        provider="openai",
                        model=model,
                        messages=body["messages"],
                        tools=tools,
                        metadata={"path": handler_path, "stream": True},
                    )
                    # Streaming: use stream_openai_message() → SSE events
                    return await self._stream_openai_via_backend(
                        body,
                        headers,
                        model,
                        request_id,
                        start_time,
                        original_tokens,
                        optimized_tokens,
                        tokens_saved,
                        transforms_applied,
                        tags,
                        optimization_latency,
                        pipeline_timing=pipeline_timing,
                        waste_signals=waste_signals_dict,
                        prefix_tracker=openai_prefix_tracker,
                        optimized_messages=optimized_messages,
                        injected_memory_text=memory_injected_text,
                        original_messages=original_client_messages,
                        backend=request_backend,
                        conversation_key=chat_conversation_key,
                        conversation_tokens_saved=chat_conversation_saved,
                    )
                else:
                    # Non-streaming: use send_openai_message() → JSON
                    backend_response = await request_backend.send_openai_message(body, headers)
                    self.pipeline_extensions.emit(
                        PipelineStage.POST_SEND,
                        operation="proxy.request",
                        request_id=request_id,
                        provider="openai",
                        model=model,
                        messages=body["messages"],
                        tools=tools,
                        response=backend_response.body,
                        metadata={
                            "path": handler_path,
                            "stream": False,
                            "status_code": backend_response.status_code,
                        },
                    )
                    self.pipeline_extensions.emit(
                        PipelineStage.RESPONSE_RECEIVED,
                        operation="proxy.request",
                        request_id=request_id,
                        provider="openai",
                        model=model,
                        response=backend_response.body,
                        metadata={
                            "path": handler_path,
                            "stream": False,
                            "status_code": backend_response.status_code,
                        },
                    )

                    if backend_response.error:
                        return JSONResponse(
                            status_code=backend_response.status_code,
                            content=backend_response.body,
                        )

                    # CCR Response Handling: intercept headroom_retrieve
                    # tool calls server-side so a Bedrock/LiteLLM
                    # OpenAI-shape response doesn't propagate a tool_call
                    # the downstream caller (e.g. Strands) can't resolve.
                    # Mirrors the Anthropic handler block (anthropic.py
                    # ~1893-2034) but on the OpenAI provider shape.
                    #
                    # NO SILENT FALLBACK: per feedback_no_silent_fallbacks
                    # we re-raise on CCR errors instead of swallowing
                    # them. The Anthropic version still swallows for
                    # legacy reasons; align it in a follow-up.
                    # TODO(#realignment): align anthropic.py CCR block to
                    # re-raise on exception so both providers fail loud.
                    if (
                        self.ccr_response_handler
                        and backend_response.body
                        and backend_response.status_code == 200
                        and self.ccr_response_handler.has_ccr_tool_calls(
                            backend_response.body, "openai"
                        )
                    ):
                        logger.info(
                            f"[{request_id}] CCR: Detected retrieval tool call "
                            f"on backend path, handling via {request_backend.name}"
                        )

                        # Continuation closure — delegates transport to
                        # the backend abstraction. We strip encoding
                        # headers for safety even though the backend
                        # owns transport (mirrors the Anthropic block).
                        async def api_call_fn(
                            msgs: list[dict[str, Any]],
                            tls: list[dict[str, Any]] | None,
                        ) -> dict[str, Any]:
                            continuation_body = {**body, "messages": msgs}
                            if tls is not None:
                                continuation_body["tools"] = tls

                            continuation_headers = {
                                k: v
                                for k, v in headers.items()
                                if k.lower()
                                not in (
                                    "content-encoding",
                                    "transfer-encoding",
                                    "accept-encoding",
                                    "content-length",
                                )
                            }

                            assert request_backend is not None
                            logger.info(
                                f"[{request_id}] CCR: Issuing continuation via "
                                f"{request_backend.name} backend "
                                f"({len(msgs)} messages)"
                            )
                            cont_resp = await request_backend.send_openai_message(
                                continuation_body, continuation_headers
                            )
                            return cont_resp.body

                        try:
                            final_resp_json = await self.ccr_response_handler.handle_response(
                                backend_response.body,
                                optimized_messages,
                                tools,
                                api_call_fn,
                                provider="openai",
                                history=original_client_messages,
                            )
                            # Turn hooks (opt-in extensions) may inspect the turn
                            # or re-drive the model before we hand back the
                            # response. Inert when no hook is registered.
                            #
                            # Known gap: unlike the two HTTP paths, a re-drive
                            # here is NOT folded into this request's token
                            # accounting — `api_call_fn` goes through the custom
                            # backend, whose usage is recorded elsewhere. Wire a
                            # TurnHookUsage through `send_openai_message` before
                            # relying on cost numbers from a backend deployment
                            # that runs re-driving hooks.
                            from headroom.proxy.turn_hooks import (
                                TurnContext,
                                run_response_hooks,
                            )

                            final_resp_json = await run_response_hooks(
                                TurnContext(
                                    provider="openai",
                                    model=str(model),
                                    messages=optimized_messages,
                                    tools=tools,
                                    config=self.config,
                                    conversation=_th_conversation,
                                ),
                                final_resp_json,
                                api_call_fn,
                            )
                            backend_response.body = final_resp_json
                            logger.info(
                                f"[{request_id}] CCR: Retrieval handled "
                                "successfully on backend path"
                            )
                        except Exception as e:
                            import traceback

                            logger.error(
                                f"[{request_id}] CCR: Response handling failed on "
                                f"backend path: {e}\n"
                                f"Traceback: {traceback.format_exc()}"
                            )
                            # No silent fallback — fail loud per
                            # feedback_no_silent_fallbacks.md.
                            raise

                    # Inline marker resolution runs OUTSIDE the tool-call
                    # gate above: the callers this flag exists for (#2509,
                    # Headroom as a LiteLLM guardrail hop) never emit a
                    # headroom_retrieve tool call, so gating on one would
                    # make the flag a no-op for exactly its use case.
                    # Non-streaming responses only.
                    if (
                        getattr(self.config, "ccr_resolve_markers_inline", False)
                        and backend_response.body
                        and backend_response.status_code == 200
                    ):
                        backend_response.body = resolve_markers_in_response(backend_response.body)

                    # Extract usage from the FINAL backend body (after
                    # any CCR resolution) so the prefix tracker counts
                    # cache stats from the LAST upstream call.
                    total_latency = (time.time() - start_time) * 1000
                    usage = backend_response.body.get("usage", {})
                    # `.get(key, default)` only falls back when the key is
                    # absent; a present-but-null count (some OpenAI-compatible
                    # backends emit these on a stopped/empty turn) would return
                    # None and crash the downstream `max(...)` arithmetic and the
                    # int-typed outcome/metrics. `usage_int` coerces both cases,
                    # matching the streaming path and the guarded cache keys below
                    # (same class as the gemini fix in #2347).
                    output_tokens = usage_int(usage.get("completion_tokens"))
                    _thinking = extract_from_usage(usage)
                    total_input_tokens = usage_int(usage.get("prompt_tokens")) or optimized_tokens

                    # Cache stats: prefer the Anthropic/Bedrock top-level
                    # keys when present (authoritative). Fall back to
                    # OpenAI's `prompt_tokens_details.cached_tokens` only
                    # if the top-level keys are absent/zero.
                    cache_read_tokens = usage.get("cache_read_input_tokens", 0) or 0
                    cache_creation_input_tokens = usage.get("cache_creation_input_tokens", 0) or 0
                    if cache_read_tokens == 0:
                        prompt_details = usage.get("prompt_tokens_details") or {}
                        cache_read_tokens = prompt_details.get("cached_tokens", 0) or 0

                    # Bedrock reports cache creation directly. Only infer
                    # when no explicit count is available. Skip inference
                    # entirely when upstream omitted prompt_tokens.
                    if cache_creation_input_tokens > 0:
                        cache_write_tokens = cache_creation_input_tokens
                    elif "prompt_tokens" in usage:
                        cache_write_tokens = _infer_openai_cache_write_tokens(
                            total_input_tokens,
                            cache_read_tokens,
                        )
                    else:
                        cache_write_tokens = 0

                    uncached_input_tokens = max(
                        0, total_input_tokens - cache_read_tokens - cache_write_tokens
                    )

                    # Cache-TTL learning seam: attribute this turn's cache outcome
                    # (hit / ttl_expiry / prefix_change) and record it BEFORE
                    # update_from_response overwrites the prior-turn state. Feeds the
                    # offline TTL learner (HEADROOM_CACHE_TTL_LEARN); best-effort.
                    stripped_snapshot = strip_injected_memory_for_snapshot(
                        optimized_messages, memory_injected_text
                    )
                    snapshot_ambiguous = stripped_snapshot is None
                    tracker_messages = (
                        optimized_messages if snapshot_ambiguous else stripped_snapshot
                    )
                    message_token_counts = message_token_counts_for_stripped_snapshot(
                        openai_prefix_tracker, optimized_messages, memory_injected_text
                    )
                    try:
                        from headroom.cache.ttl_observations import (
                            observations_enabled,
                            record_cache_observation,
                        )

                        # Only run the extra attribution when something reads
                        # it: the TTL learner, or this turn's telemetry.
                        if (observations_enabled() or capturing_turn()) and hasattr(
                            openai_prefix_tracker, "classify_cache_miss"
                        ):
                            record_cache_observation(
                                provider="openai",
                                model=model,
                                attribution=note_cache_attribution(
                                    openai_prefix_tracker.classify_cache_miss(
                                        cache_read_tokens=cache_read_tokens,
                                        current_forwarded_messages=tracker_messages,
                                    )
                                ),
                            )
                    except Exception as e:
                        logger.debug(
                            "[%s] cache observation (openai chat, backend) failed: %s",
                            request_id,
                            describe_exception(e),
                        )

                    if not snapshot_ambiguous:
                        openai_prefix_tracker.update_from_response(
                            cache_read_tokens=cache_read_tokens,
                            cache_write_tokens=cache_write_tokens,
                            messages=tracker_messages,
                            message_token_counts=message_token_counts,
                            original_messages=original_client_messages,
                            max_frozen_messages=max_frozen_messages_for_injected_memory(
                                memory_injected_text
                            ),
                        )

                    await self._record_request_outcome(
                        RequestOutcome(
                            request_id=request_id,
                            provider=request_backend.name,
                            model=model,
                            original_tokens=original_tokens,
                            # Local count, same tokenizer as original_tokens, so
                            # every delta built from the pair is coherent. The
                            # provider's own number rides along separately for
                            # billing — see RequestOutcome's field docs.
                            optimized_tokens=optimized_tokens,
                            provider_input_tokens=total_input_tokens,
                            output_tokens=output_tokens,
                            thinking_tokens=_thinking.tokens,
                            thinking_inferred=_thinking.inferred,
                            tokens_saved=tokens_saved,
                            attempted_input_tokens=optimized_tokens + tokens_saved,
                            cache_read_tokens=cache_read_tokens,
                            cache_write_tokens=cache_write_tokens,
                            uncached_input_tokens=uncached_input_tokens,
                            total_latency_ms=total_latency,
                            overhead_ms=optimization_latency,
                            pipeline_timing=pipeline_timing,
                            waste_signals=waste_signals_dict,
                            transforms_applied=tuple(transforms_applied),
                            num_messages=len(body.get("messages", [])),
                            tags=tags or {},
                            request_messages=body.get("messages")
                            if getattr(self.config, "log_full_messages", False)
                            else None,
                            client=client,
                            conversation_key=chat_conversation_key,
                            conversation_tokens_saved=chat_conversation_saved,
                        )
                    )

                    if tokens_saved > 0:
                        logger.info(
                            f"[{request_id}] {safe_id(model)}: {original_tokens:,} → {optimized_tokens:,} "
                            f"(saved {tokens_saved:,} tokens) via {request_backend.name}"
                        )

                    return JSONResponse(
                        status_code=backend_response.status_code,
                        content=backend_response.body,
                    )
            except Exception as e:
                logger.error(f"[{request_id}] Backend error: {e}")
                return JSONResponse(
                    status_code=500,
                    content=public_errors.openai_error_body(
                        public_errors.classify_or_internal(e),
                        request_id=str(request_id),
                        error_type="api_error",
                    ),
                )

        # Direct OpenAI API (no backend configured). Reuse the upstream resolved
        # once at request entry (custom base → Grok CLI → process default): the
        # local ``custom_upstream_base_url`` above is custom-header only, and the
        # same value already decided which extra headers were merged, so routing
        # and header policy cannot drift apart.
        url = build_copilot_upstream_url(
            upstream_base_url,
            handler_path,
        )
        url = _append_request_query(url, request.url.query)

        # The tool stays resident for the session so the tools array is
        # byte-stable, but the model has nothing to call it with unless this body
        # carries a marker. A turn with none keeps its real stream: buffering it
        # would make time-to-first-byte the whole generation for nothing (#3071).
        # Checking for the tool too keeps a bypassed turn, which got none, streaming.
        buffered_chat_ccr = (
            chat_stream_ccr_eligible
            and has_ccr_retrieve_tool(body.get("tools"))
            and _chat_body_has_ccr_marker(body)
        )
        buffered_chat_include_usage = False
        buffered_chat_continuation_status: int | None = None
        if buffered_chat_ccr:
            buffered_chat_include_usage = _take_stream_options_for_buffered_chat(body)
            body["stream"] = False
            # A strict gateway rejects `stream: false` with `Accept: text/event-stream` (#3078).
            _accept_key = next((k for k in headers if k.lower() == "accept"), "accept")
            headers[_accept_key] = "application/json"
            logger.info(
                f"[{request_id}] CCR: buffering streaming chat turn "
                "(stream:false upstream, resynthesized as chat.completion.chunk)"
            )

        try:
            if stream and not buffered_chat_ccr:
                # Request usage stats for accurate token counting instead of
                # byte-based estimation — without overriding an explicit client
                # choice (see _apply_stream_usage_option).
                _apply_stream_usage_option(body)

                self.pipeline_extensions.emit(
                    PipelineStage.POST_SEND,
                    operation="proxy.request",
                    request_id=request_id,
                    provider="openai",
                    model=model,
                    messages=body["messages"],
                    tools=tools,
                    metadata={"path": handler_path, "stream": True},
                )
                return await self._stream_response(
                    url,
                    headers,
                    body,
                    "openai",
                    model,
                    request_id,
                    original_tokens,
                    optimized_tokens,
                    tokens_saved,
                    transforms_applied,
                    tags,
                    optimization_latency,
                    pipeline_timing=pipeline_timing,
                    prefix_tracker=openai_prefix_tracker,
                    injected_memory_text=memory_injected_text,
                    original_messages=original_client_messages,
                    outcome_provider=openai_chat_outcome_provider,
                    conversation_key=chat_conversation_key,
                    conversation_tokens_saved=chat_conversation_saved,
                    # The proxy's own headroom_retrieve is withheld from the
                    # client and answered in a continuation round, on every
                    # turn it is declared: a model may call it for a marker
                    # an earlier turn carried.
                    serve_ccr_retrieval=ccr_tool_injected,
                )

            async def _direct_chat_turn() -> Response:
                # Usage, the prefix tracker, savings and CCR continuations all
                # live in here, so a buffered turn is accounted for exactly like
                # a non-streaming one instead of through a second copy.
                nonlocal headers, buffered_chat_continuation_status
                headers = await apply_copilot_api_auth(headers, url=url)
                headers = apply_openai_api_key_fallback(
                    headers,
                    upstream_url=upstream_base_url,
                    config=self.config,
                    request_id=request_id,
                )
                response = await self._retry_request("POST", url, headers, body)

                # Turn hooks: a registered extension may re-drive this turn
                # (e.g. resolve a tool the model asked to load) before we treat
                # the response as final. Buffered path only; no-op when no hook
                # is registered.
                from headroom.proxy.turn_hooks import (
                    TurnContext as _TurnContext,
                )
                from headroom.proxy.turn_hooks import (
                    registered_turn_hooks as _registered_turn_hooks,
                )
                from headroom.proxy.turn_hooks import (
                    run_response_hooks,
                )

                # Tokens the hook's own re-drives cost. Stays at zero unless a
                # hook actually calls the model again.
                _hook_usage = TurnHookUsage()

                # A buffered turn only ran stream-safe on_request hooks (that is
                # decided before dispatch), so it skips their response half too.
                if (
                    _registered_turn_hooks()
                    and response.status_code == 200
                    and not buffered_chat_ccr
                ):
                    try:
                        _hook_resp_json = response.json()
                    except (ValueError, json.JSONDecodeError):
                        _hook_resp_json = None
                    if isinstance(_hook_resp_json, dict):
                        # The call we already made counts too. If the hook
                        # replaces the response, this original is the one nobody
                        # else will read.
                        _hook_usage.record(_hook_resp_json, **CHAT_USAGE_KEYS)
                        _hook_ctx = _th_ctx or _TurnContext(
                            provider="openai",
                            model=str(model),
                            messages=body["messages"],
                            tools=body.get("tools"),
                            config=self.config,
                            tags=tags,
                            conversation=_th_conversation,
                        )

                        async def _hook_call_model(_msgs):
                            body["messages"] = _msgs
                            if _hook_ctx.tools is not None:
                                body["tools"] = _hook_ctx.tools
                            _r = await self._retry_request("POST", url, headers, body)
                            _r_json = _r.json()
                            _hook_usage.record(_r_json, **CHAT_USAGE_KEYS)
                            return _r_json

                        # Same restore as the Responses path: the re-drive rewrote
                        # body so the next upstream call carried the hook's turn,
                        # but everything below is accounting for the request the
                        # client made, not the proxy's internal detour.
                        _hook_body_messages = body.get("messages")
                        _hook_body_tools = body.get("tools")
                        try:
                            _hook_final = await run_response_hooks(
                                _hook_ctx, _hook_resp_json, _hook_call_model
                            )
                        finally:
                            if _hook_body_messages is not None:
                                body["messages"] = _hook_body_messages
                            if _hook_body_tools is not None:
                                body["tools"] = _hook_body_tools
                        # Drop whichever response the usage block below reads;
                        # what is left is the spend nothing else records.
                        _hook_usage.settle(_hook_final)
                        if _hook_final is not _hook_resp_json:
                            response = httpx.Response(
                                status_code=200,
                                headers={
                                    k: v
                                    for k, v in response.headers.items()
                                    if k.lower() not in ("content-encoding", "content-length")
                                },
                                content=json.dumps(_hook_final).encode(),
                            )

                self.pipeline_extensions.emit(
                    PipelineStage.POST_SEND,
                    operation="proxy.request",
                    request_id=request_id,
                    provider="openai",
                    model=model,
                    messages=body["messages"],
                    tools=tools,
                    response=response,
                    metadata={
                        "path": handler_path,
                        "stream": False,
                        "status_code": response.status_code,
                    },
                )
                self.pipeline_extensions.emit(
                    PipelineStage.RESPONSE_RECEIVED,
                    operation="proxy.request",
                    request_id=request_id,
                    provider="openai",
                    model=model,
                    response=response,
                    metadata={
                        "path": handler_path,
                        "stream": False,
                        "status_code": response.status_code,
                    },
                )

                # Full diagnostic dump on upstream errors (OpenAI handler)
                if response.status_code >= 400:
                    try:
                        err_body = response.json()
                        err_msg = err_body.get("error", {}).get("message", "")
                        err_type = err_body.get("error", {}).get("type", "")
                    except Exception:
                        err_body = {"raw": response.text[:2000]}
                        err_msg = str(response.text[:500])
                        err_type = "parse_error"

                    logger.warning(
                        f"[{request_id}] UPSTREAM_ERROR "
                        f"status={response.status_code} "
                        f"error_type={upstream_text_for_log(str(err_type))} "
                        f"error_msg={upstream_text_for_log(repr(err_msg))} "
                        f"model={safe_id(model)} "
                        f"compressed={'yes' if transforms_applied else 'no'} "
                        f"transforms={transforms_applied} "
                        f"original_tokens={original_tokens} "
                        f"optimized_tokens={optimized_tokens} "
                        f"message_count={len(body.get('messages', []))} "
                        f"stream={stream}"
                    )

                    # Diagnostic dump — OFF by default (can contain cleartext
                    # prompt/tool/system content). Opt in via HEADROOM_DEBUG_DUMP
                    # (=1 redacted, =full with content); never in stateless mode.
                    dump_mode = _debug_dump_mode(self.config)
                    if dump_mode != "off":
                        try:
                            from headroom import paths as _hr_paths

                            debug_dir = _hr_paths.debug_400_dir()
                            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                            debug_file = debug_dir / f"{ts}_{request_id}.json"

                            safe_headers = redact_dump_headers(
                                headers, self.config.openai_extra_headers or {}
                            )

                            redact = dump_mode == "redacted"
                            messages_sent = body.get("messages")
                            original_dump: Any = (
                                original_messages
                                if original_messages is not body.get("messages")
                                else "__same_as_sent__"
                            )
                            tools_sent = body.get("tools")
                            system_prompt = body.get("system")
                            if redact:
                                messages_sent = _redact_debug_value(messages_sent)
                                if original_dump != "__same_as_sent__":
                                    original_dump = _redact_debug_value(original_dump)
                                tools_sent = _redact_debug_value(tools_sent)
                                system_prompt = _redact_debug_value(system_prompt)

                            debug_payload = {
                                "request_id": request_id,
                                "timestamp": datetime.now().isoformat(),
                                "dump_mode": dump_mode,
                                "status_code": response.status_code,
                                "error_response": err_body,
                                "model": model,
                                "stream": stream,
                                "headers": safe_headers,
                                "compression": {
                                    "was_compressed": bool(transforms_applied),
                                    "transforms": transforms_applied,
                                    "original_tokens": original_tokens,
                                    "optimized_tokens": optimized_tokens,
                                    "tokens_saved": tokens_saved,
                                    "compression_failed": _compression_failed,
                                },
                                "tools_sent": tools_sent,
                                "tool_count": len(body.get("tools") or []),
                                "original_tool_count": len(_original_tools or []),
                                "messages_sent": messages_sent,
                                "message_count": len(body.get("messages", [])),
                                "original_messages": original_dump,
                                "original_message_count": len(original_messages),
                                "system_prompt": system_prompt,
                            }

                            write_owner_only_json(debug_file, debug_payload)

                            logger.warning(f"[{request_id}] Debug dump ({dump_mode}): {debug_file}")
                        except Exception as dump_err:
                            logger.error(f"[{request_id}] Failed to write debug dump: {dump_err}")

                # Bound here so the RequestOutcome emit below can never hit an
                # unbound name on an except or early-exit path — an accounting
                # field must not be able to 500 a live request.
                _thinking = ThinkingTokens()
                total_latency = (time.time() - start_time) * 1000

                # ── CCR retrieval resolution (direct chat path) ──────────
                # Every other path answers a `headroom_retrieve` call:
                # gateway_turn.py, the Gemini and Anthropic handlers, the custom
                # backend branch above, and Responses. This branch did not, so a
                # tool the proxy itself injects (`ccr_inject_tool` defaults True)
                # reached the client as a `tool_calls` entry for a function it
                # never declared and cannot implement — stalling any agent loop
                # driven off `finish_reason`.
                #
                # The continuation is a real, billed upstream call, so it is
                # recorded into `_hook_usage` exactly like a turn-hook re-drive:
                # `settle(final)` drops the one response the usage block below
                # reads and totals the rest. Counting only the last call would
                # let retrieval hide its own cost, which is the mistake the
                # matching comment on the re-drive block below warns about.
                _ccr_final_json: dict[str, Any] | None = None
                _ccr_cont_error: int | None = None
                if self.ccr_response_handler is not None and response.status_code == 200:
                    try:
                        _pre_ccr_json = response.json()
                    except Exception:  # pragma: no cover - non-JSON upstream
                        _pre_ccr_json = None
                    if _pre_ccr_json and self.ccr_response_handler.has_ccr_tool_calls(
                        _pre_ccr_json, "openai"
                    ):
                        logger.info(
                            f"[{request_id}] CCR: retrieval tool call on the direct "
                            "chat path, resolving before replying"
                        )

                        async def _ccr_api_call_fn(
                            msgs: list[dict[str, Any]],
                            tls: list[dict[str, Any]] | None,
                        ) -> dict[str, Any]:
                            continuation_body = {**body, "messages": msgs}
                            if tls is not None:
                                continuation_body["tools"] = tls
                            # A continuation is always non-streaming, whatever
                            # the client asked for.
                            continuation_body.pop("stream", None)
                            continuation_headers = {
                                k: v
                                for k, v in headers.items()
                                if k.lower()
                                not in (
                                    "accept",
                                    "content-type",
                                    "content-length",
                                    "content-encoding",
                                )
                            }
                            continuation_headers["content-type"] = "application/json"
                            continuation_headers["accept"] = "application/json"
                            nonlocal _ccr_cont_error
                            cont = await self._retry_request(
                                "POST", url, continuation_headers, continuation_body
                            )
                            # `_retry_request` returns non-2xx verbatim for
                            # everything it will not retry, so the status has to
                            # be checked before the body is treated as an answer.
                            # Without this an upstream 401, or an exhausted 429,
                            # reaches the client as HTTP 200 carrying an error
                            # object.
                            if not 200 <= cont.status_code < 300:
                                # Status only. The body is untrusted upstream
                                # content and never leaves this branch.
                                _ccr_cont_error = cont.status_code
                                raise CCRContinuationHTTPError(cont.status_code)
                            cont_json: dict[str, Any] = cont.json()
                            _hook_usage.record(cont_json, **CHAT_USAGE_KEYS)
                            return cont_json

                        try:
                            _hook_usage.record(_pre_ccr_json, **CHAT_USAGE_KEYS)
                            _ccr_final_json = await self.ccr_response_handler.handle_response(
                                _pre_ccr_json,
                                optimized_messages,
                                tools,
                                _ccr_api_call_fn,
                                provider="openai",
                                history=original_client_messages,
                            )
                            # `handle_response` swallows a continuation failure
                            # and hands back the response it already had, so a
                            # failed turn is only detectable here. Identity —
                            # not equality — is the signal that nothing was
                            # resolved, and it also covers max-rounds
                            # exhaustion. Dropping back to `None` makes the
                            # return below forward the upstream bytes verbatim
                            # instead of re-serializing a dict that came from
                            # them, which is what byte-faithful forwarding
                            # means on a path that changed nothing.
                            if _ccr_cont_error is not None or _ccr_final_json is _pre_ccr_json:
                                if _ccr_cont_error is not None:
                                    buffered_chat_continuation_status = _ccr_cont_error
                                    logger.warning(
                                        f"[{request_id}] CCR: continuation returned HTTP "
                                        f"{_ccr_cont_error}; forwarding the upstream reply "
                                        "unchanged"
                                    )
                                else:
                                    logger.warning(
                                        f"[{request_id}] CCR: retrieval did not resolve; "
                                        "forwarding the upstream reply unchanged"
                                    )
                                _ccr_final_json = None
                                _hook_usage.settle(_pre_ccr_json)
                            else:
                                _hook_usage.settle(_ccr_final_json)
                        except Exception as ccr_err:
                            # Fail open to the model's own reply rather than 502 a
                            # turn the client could still act on.
                            logger.warning(
                                f"[{request_id}] CCR: direct-path resolution failed "
                                f"({type(ccr_err).__name__}: {ccr_err}); forwarding "
                                "the upstream reply unchanged"
                            )
                            _ccr_final_json = None
                            _hook_usage.settle(_pre_ccr_json)

                total_input_tokens = optimized_tokens  # fallback
                output_tokens = 0
                cache_read_tokens = 0
                resp_json = None
                try:
                    resp_json = _ccr_final_json if _ccr_final_json is not None else response.json()
                    usage = resp_json.get("usage", {})
                    # Coerce present-but-null counts: the arithmetic below
                    # (`_infer_openai_cache_write_tokens`, `max(...)`) runs
                    # outside this try, so a null `prompt_tokens`/`cached_tokens`
                    # would otherwise raise an uncaught TypeError and 500 the
                    # request (same class as the gemini fix in #2347).
                    total_input_tokens = usage_int(usage.get("prompt_tokens")) or optimized_tokens
                    output_tokens = usage_int(usage.get("completion_tokens"))
                    _thinking = extract_from_usage(usage)
                    # OpenAI returns cached_tokens in prompt_tokens_details
                    # These are charged at 50% of the input price
                    prompt_details = usage.get("prompt_tokens_details") or {}
                    cache_read_tokens = usage_int(prompt_details.get("cached_tokens"))
                except (KeyError, TypeError, AttributeError) as e:
                    logger.debug(
                        f"[{request_id}] Failed to extract cached tokens from OpenAI response: {e}"
                    )

                # Add what the hook's re-drives cost — see the matching block on
                # the Responses path. A tool-search reload is a whole extra model
                # call; counting only the last one lets the feature hide its own
                # overhead behind the saving it is claiming.
                if _hook_usage.extra_calls:
                    total_input_tokens += _hook_usage.input_tokens
                    output_tokens += _hook_usage.output_tokens
                    cache_read_tokens += _hook_usage.cache_read_tokens
                    logger.debug(
                        f"[{request_id}] turn hook: {_hook_usage.extra_calls} unaccounted call(s): "
                        f"+{_hook_usage.input_tokens} in / "
                        f"+{_hook_usage.output_tokens} out"
                    )

                # Update prefix cache tracker for next turn
                cache_write_tokens = _infer_openai_cache_write_tokens(
                    total_input_tokens,
                    cache_read_tokens,
                )
                # Cache-TTL learning seam (see the /v1/chat path above): record the
                # cache-outcome attribution before update_from_response. Best-effort.
                stripped_snapshot = strip_injected_memory_for_snapshot(
                    optimized_messages, memory_injected_text
                )
                snapshot_ambiguous = stripped_snapshot is None
                tracker_messages = optimized_messages if snapshot_ambiguous else stripped_snapshot
                message_token_counts = message_token_counts_for_stripped_snapshot(
                    openai_prefix_tracker, optimized_messages, memory_injected_text
                )
                try:
                    from headroom.cache.ttl_observations import (
                        observations_enabled,
                        record_cache_observation,
                    )

                    if (observations_enabled() or capturing_turn()) and hasattr(
                        openai_prefix_tracker, "classify_cache_miss"
                    ):
                        record_cache_observation(
                            provider="openai",
                            model=model,
                            attribution=note_cache_attribution(
                                openai_prefix_tracker.classify_cache_miss(
                                    cache_read_tokens=cache_read_tokens,
                                    current_forwarded_messages=tracker_messages,
                                )
                            ),
                        )
                except Exception as e:
                    logger.debug(
                        "[%s] cache observation (openai chat, direct) failed: %s",
                        request_id,
                        describe_exception(e),
                    )

                if not snapshot_ambiguous:
                    openai_prefix_tracker.update_from_response(
                        cache_read_tokens=cache_read_tokens,
                        cache_write_tokens=cache_write_tokens,
                        messages=tracker_messages,
                        message_token_counts=message_token_counts,
                        original_messages=original_client_messages,
                        max_frozen_messages=max_frozen_messages_for_injected_memory(
                            memory_injected_text
                        ),
                    )

                # OpenAI has no write penalty — uncached = total - cached
                uncached_input_tokens = max(0, total_input_tokens - cache_read_tokens)

                # Cost is recorded exactly once by the outcome funnel below
                # (_record_request_outcome -> emit_request_outcome -> cost_tracker.
                # record_tokens); recording here too double-counted spend + budget.

                # Memory: handle memory tool calls in OpenAI Chat Completions response.
                # After executing tools, send a continuation request so the model
                # can produce a final user-facing response (not just tool_calls).
                _memory_continued = False
                if (
                    self.memory_handler
                    and memory_user_id
                    and resp_json
                    and response.status_code == 200
                    and server_memory_tool_names
                    and self.memory_handler.has_memory_tool_calls(resp_json, "openai")
                ):
                    try:
                        tool_results = await self.memory_handler.handle_memory_tool_calls(
                            resp_json,
                            memory_user_id,
                            "openai",
                            request_context=memory_request_ctx,
                            tool_names=server_memory_tool_names,
                        )
                        if tool_results:
                            # Build continuation: original messages + assistant tool_calls + tool results
                            assistant_msg = resp_json.get("choices", [{}])[0].get("message", {})
                            continuation_messages = list(optimized_messages)
                            continuation_messages.append(assistant_msg)
                            continuation_messages.extend(tool_results)

                            continuation_body = {
                                **body,
                                "messages": continuation_messages,
                            }

                            cont_response = await self._retry_request(
                                "POST", url, headers, continuation_body
                            )
                            if cont_response.status_code == 200:
                                resp_json = cont_response.json()
                                response = cont_response
                                _memory_continued = True

                            logger.info(
                                f"[{request_id}] Memory: Handled {len(tool_results)} "
                                f"tool call(s) with continuation for user {memory_user_id}"
                            )
                    except Exception as e:
                        logger.warning(f"[{request_id}] Memory tool handling failed: {e}")

                # The body the client gets: CCR-resolved when retrieval ran,
                # else the upstream bytes. The cache stores the same bytes, so
                # a replay answers like the first caller was answered, and a
                # reply still asking for headroom_retrieve is never stored.
                _reply_body = (
                    json.dumps(_ccr_final_json).encode()
                    if _ccr_final_json is not None
                    else response.content
                )
                _ccr_unresolved = bool(
                    self.ccr_response_handler is not None
                    and isinstance(resp_json, dict)
                    and resp_json
                    and self.ccr_response_handler.has_ccr_tool_calls(resp_json, "openai")
                )

                # Cache response under the SAME key it was looked up by:
                # cache_lookup_messages is the raw pre-mutation snapshot, not
                # the live (hooked) `messages` (#327).
                #
                # ``not stream`` mirrors the read gate at the cache lookup
                # above. A buffered turn reaches this point with ``stream`` still
                # true, and a response built for a stream:true request must not
                # answer a later non-streaming caller (#3019).
                if (
                    self.cache
                    and not stream
                    and cache_partition is not None
                    and response.status_code == 200
                    and not _ccr_unresolved
                    # A memory continuation replaced `response` after CCR resolved the
                    # reply: the client got the CCR body, so no stored body matches it.
                    and not (_memory_continued and _ccr_final_json is not None)
                ):
                    await self.cache.set(
                        cache_lookup_messages,
                        model,
                        _reply_body,
                        dict(response.headers),
                        tokens_saved,
                        partition=cache_partition,
                        **cache_key_fields,
                    )

                # Capture Codex rate-limit window data from response headers
                from headroom.subscription.codex_rate_limits import (
                    get_codex_rate_limit_state,
                )

                get_codex_rate_limit_state().update_from_headers(dict(response.headers))

                # Tag the metric/log with auth_mode + endpoint so the
                # dashboard can break down by client class (PAYG vs
                # subscription vs OAuth) without re-classifying.
                _auth_mode_chat = getattr(request.state, "auth_mode", None)
                _chat_log_tags = {
                    **(tags or {}),
                    "auth_mode": _auth_mode_chat.value if _auth_mode_chat else "payg",
                    "endpoint": "chat_completions",
                }

                # OpenAI Chat direct (non-backend) non-streaming.
                # Fallback denominator: full pre-comp size — see
                # equivalent note at the backend-routed sibling.
                from headroom.proxy.helpers import compute_turn_id

                await self._record_request_outcome(
                    RequestOutcome(
                        request_id=request_id,
                        provider=openai_chat_outcome_provider,
                        model=model,
                        status_code=response.status_code,
                        original_tokens=original_tokens,
                        # Same-tokenizer pair; provider count carried separately.
                        optimized_tokens=optimized_tokens,
                        provider_input_tokens=total_input_tokens,
                        output_tokens=output_tokens,
                        thinking_tokens=_thinking.tokens,
                        thinking_inferred=_thinking.inferred,
                        tokens_saved=tokens_saved,
                        attempted_input_tokens=optimized_tokens + tokens_saved,
                        cache_read_tokens=cache_read_tokens,
                        cache_write_tokens=cache_write_tokens,
                        uncached_input_tokens=uncached_input_tokens,
                        cache_inferred=True,
                        total_latency_ms=total_latency,
                        overhead_ms=optimization_latency,
                        pipeline_timing=pipeline_timing,
                        waste_signals=waste_signals_dict,
                        transforms_applied=tuple(transforms_applied),
                        num_messages=len(body.get("messages", [])),
                        tags=_chat_log_tags,
                        turn_id=compute_turn_id(model, body.get("system"), body.get("messages")),
                        request_messages=body.get("messages")
                        if getattr(self.config, "log_full_messages", False)
                        else None,
                        client=client,
                        conversation_key=chat_conversation_key,
                        conversation_tokens_saved=chat_conversation_saved,
                    )
                )

                if tokens_saved > 0:
                    logger.info(
                        f"[{request_id}] {safe_id(model)}: {original_tokens:,} → {optimized_tokens:,} "
                        f"(saved {tokens_saved:,} tokens)"
                    )

                # Remove compression headers since httpx already decompressed the response
                response_headers = _sanitize_forwarded_response_headers(response.headers)

                # Inject Headroom compression metrics (for SaaS metering)
                response_headers["x-headroom-tokens-before"] = str(original_tokens)
                response_headers["x-headroom-tokens-after"] = str(optimized_tokens)
                response_headers["x-headroom-tokens-saved"] = str(tokens_saved)
                response_headers["x-headroom-model"] = model
                if transforms_applied:
                    response_headers["x-headroom-transforms"] = ",".join(
                        header_safe_transforms(transforms_applied)
                    )
                if cache_read_tokens > 0:
                    response_headers["x-headroom-cached"] = "true"
                if _compression_failed:
                    response_headers["x-headroom-compression-failed"] = "true"

                # Inline marker resolution, non-streaming only. The direct
                # path has no CCR tool-call handling at all, which is
                # exactly the #2509 shape: markers would otherwise reach
                # the client as raw text.
                if (
                    getattr(self.config, "ccr_resolve_markers_inline", False)
                    and resp_json
                    and response.status_code == 200
                ):
                    resolved_json = resolve_markers_in_response(resp_json)
                    return Response(
                        content=json.dumps(resolved_json).encode(),
                        status_code=response.status_code,
                        headers=response_headers,
                    )

                return Response(
                    content=_reply_body,
                    status_code=response.status_code,
                    headers=response_headers,
                )

            if not buffered_chat_ccr:
                return await _direct_chat_turn()

            async def _buffered_chat_turn() -> Response:
                return _buffered_chat_reply_as_sse(
                    await _direct_chat_turn(),
                    ccr_response_handler=_ccr_handler,
                    include_usage=buffered_chat_include_usage,
                    continuation_status=buffered_chat_continuation_status,
                    request_id=request_id,
                )

            async def _record_buffered_failure(**_: Any) -> None:
                # The shared wrapper only knows "openai"; keep the label this
                # handler uses for xAI and custom upstreams.
                await self.metrics.record_failed(provider=openai_chat_outcome_provider)

            _buffered_call = buffered_ccr_asgi_call(
                operation=asyncio.create_task(_buffered_chat_turn()),
                fmt=OPENAI_ERROR_FORMAT,
                grace_seconds=self.config.buffered_ccr_grace_seconds,
                record_failed=_record_buffered_failure,
                request_id=request_id,
            )

            class _BufferedCCRResponse(Response):
                async def __call__(self, scope, receive, send):  # noqa: ANN001
                    await _buffered_call(scope, receive, send)

            return _BufferedCCRResponse(media_type="text/event-stream")
        except Exception as e:
            await self.metrics.record_failed(provider=openai_chat_outcome_provider)
            # Error names the failure; text and traceback go to debug.
            log_request_failure(
                request_id,
                "OpenAI request",
                e,
                provider=openai_chat_outcome_provider,
                model=model,
            )
            if is_watchdog_timeout(e):
                return JSONResponse(
                    status_code=504,
                    content=public_errors.openai_error_body(
                        public_errors.UPSTREAM_TIMEOUT, request_id=str(request_id)
                    ),
                )
            # Return sanitized error message to client (don't expose internal details)
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "message": "An error occurred while processing your request. Please try again.",
                        "type": "server_error",
                        "code": "proxy_error",
                    }
                },
            )

    async def handle_openai_responses(
        self,
        request: Request,
    ) -> Response | StreamingResponse:
        """Handle OpenAI /v1/responses endpoint (new Responses API).

        The Responses API differs from /v1/chat/completions:
        - Input: `input` (string or array) instead of `messages`
        - System: `instructions` instead of system message
        - Output: `output[]` array instead of `choices[].message`
        - State: `previous_response_id` for multi-turn
        - Built-in tools: web_search, file_search, code_interpreter
        """
        from fastapi import HTTPException
        from fastapi.responses import JSONResponse, Response, StreamingResponse

        from headroom.proxy.body_forwarding import BodyMutationTracker
        from headroom.proxy.helpers import (
            MAX_REQUEST_BODY_SIZE,
            read_request_json_with_bytes,
        )
        from headroom.proxy.request_limit_policy import COMPRESSION_BODY_MAX_BYTES
        from headroom.utils import extract_user_query

        start_time = time.time()
        request_id = await self._next_request_id()

        # Phase F PR-F1: classify auth mode at request entry. The result
        # is stored on `request.state` so downstream handlers (cache
        # gates, header injection, lossy-compressor gates) read it
        # without re-classifying. Pure function, well under 10us.
        auth_mode = classify_auth_mode(request.headers)
        request.state.auth_mode = auth_mode
        logger.debug(f"[{request_id}] auth_mode_classified mode={auth_mode.value}")

        # Phase F PR-F3: resolve per-tenant TOIN key (header / hash /
        # global) and populate the request-scoped ContextVar that
        # SmartCrusher's deep-stack `record_compression` reads. See
        # `headroom/proxy/tenant_key.py` for the threat model and the
        # resolution rules.
        tenant_key, tenant_key_source = resolve_tenant_key(request)
        request.state.tenant_key = tenant_key
        request.state.tenant_key_source = tenant_key_source
        set_request_tenant_key(tenant_key)

        # Check request body size
        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > MAX_REQUEST_BODY_SIZE:
            return JSONResponse(
                status_code=413,
                content={
                    "error": {
                        "message": f"Request body too large. Maximum size is {MAX_REQUEST_BODY_SIZE // (1024 * 1024)}MB",
                        "type": "invalid_request_error",
                        "code": "request_too_large",
                    }
                },
            )

        # Parse request. Keep the original (post-content-decoding) bytes so a
        # request we never mutate is forwarded byte-for-byte instead of being
        # canonically re-serialized. Codex Desktop posts whose body differs
        # from our re-serialization are rejected upstream with HTTP 400
        # (#1542); byte-faithful passthrough avoids that.
        try:
            body, original_body_bytes = await read_request_json_with_bytes(request)
        except RequestBodyTooLarge:
            raise
        except (json.JSONDecodeError, ValueError) as e:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": invalid_request_body_message(e),
                        "type": "invalid_request_error",
                        "code": "invalid_json",
                    }
                },
            )

        body_mutation_tracker = BodyMutationTracker()
        _bypass = self._headroom_bypass_enabled(request.headers)
        if _bypass:
            logger.info(
                "[%s] Responses passthrough reason=bypass_header mutation=disabled",
                request_id,
            )

        from headroom.proxy.helpers import capture_codex_wire_debug

        capture_codex_wire_debug(
            "http_inbound_request",
            request_id=request_id,
            transport="http",
            direction="client_to_headroom",
            method=request.method,
            url=str(request.url),
            headers=dict(request.headers.items()),
            body=body,
            metadata={"path": request.url.path, "stream": body.get("stream", False)},
        )
        # One holdout arm per request. Output shaping runs in the compression
        # pass and again before the send; deriving the key twice (from
        # different body views) could put one request in both arms, and the
        # ledger reads the first. Derived from the body as the client sent it,
        # before the create hooks below, which is the body headroom-kiro
        # decides its steering on; a hook that drops ``instructions`` or
        # steers the user turn then cannot move the arm. Bypassed requests
        # are never shaped, so they derive no key.
        from headroom.proxy.output_arm_key import output_arm_key, remember_response_arm_key

        _output_arm_key = None if _bypass else output_arm_key(body, request.headers)
        # Before every stage that reads the body, so a hook's replacement is
        # what compression, deferral, token counting, pricing and the
        # stream/buffered dispatch all see.
        if not _bypass and await run_responses_create_hooks(
            body, headers=request.headers, transport="http"
        ):
            body_mutation_tracker.mark_mutated("responses_create_hook")
        model = body.get("model", "unknown")
        stream = body.get("stream", False)

        # /v1/responses uses provider-specific CompressionUnit extraction
        # below, then routes mutable text through ContentRouter. The
        # standalone Rust proxy has native item-aware handling, but the
        # Python CLI runtime does not run that proxy today. We synthesise a
        # minimal `messages` list purely for downstream memory injection and
        # telemetry; list-typed `input` is consulted directly by the unit
        # extraction helpers.
        #
        # Before anything reads `input`: drop web_search_call history from a
        # request that declares no web_search tool (Codex local compaction).
        # A bypass request asked for its bytes untouched, so it is left alone.
        if not _bypass and _drop_undeclared_web_search_calls(body, request_id=request_id):
            body_mutation_tracker.mark_mutated("responses_web_search_history")
        input_data = body.get("input", "")
        instructions = body.get("instructions")
        from headroom.telemetry.session import record_images

        record_images(input_data, request_id)

        messages: list[dict[str, Any]] = []
        if instructions:
            messages.append({"role": "system", "content": instructions})
        if isinstance(input_data, str):
            messages.append({"role": "user", "content": input_data})

        headers = dict(request.headers.items())
        headers.pop("host", None)
        headers.pop("content-length", None)
        # The parsed request body has already been content-decoded. Remove
        # entity headers that described the client-to-proxy wire body.
        headers.pop("content-encoding", None)
        headers.pop("transfer-encoding", None)
        # Strip accept-encoding so httpx negotiates its own encoding.
        # Cloudflare Workers forward "br, zstd" which OpenAI may honor;
        # if httpx lacks brotli support the response body is undecipherable → 502.
        headers.pop("accept-encoding", None)
        # Strip content-encoding: read_request_json_with_bytes already decoded
        # the inbound body (zstd/gzip/deflate/br), so the bytes we forward are
        # plain. Leaving a stale content-encoding header makes the upstream try
        # to decompress already-decoded JSON and reject it with HTTP 400 (#1542).
        headers.pop("content-encoding", None)
        tags = extract_tags(headers)
        from headroom.proxy.savings_attribution import bind_scope

        bind_scope(tags, request.scope)
        begin_turn(
            tags,
            dialect="openai_responses",
            inbound=original_body_bytes,
            model=model,
            # The outcome carries a conversation key only for a turn whose
            # savings are booked against one. Called by the read job on the
            # client's bytes; the tenant is read now, from this request.
            conversation=functools.partial(
                responses_conversation,
                session_id=_responses_session_header(request.headers),
                tenant=get_current_tenant_key(),
            ),
        )
        client = classify_client(headers)

        # PR-A5 (P5-49): strip internal x-headroom-* from upstream-bound
        # headers AFTER `_extract_tags` reads them. Memory user-id reads
        # `request.headers` below.
        from headroom.proxy.helpers import (
            _strip_internal_headers,
            log_outbound_headers,
            merge_extra_headers,
        )

        _pre_strip_count_resp = sum(1 for k in headers if k.lower().startswith("x-headroom-"))
        headers = _strip_internal_headers(headers)
        # Client header and resolved candidate are different values. CCR and
        # the secret-header gate see only x-headroom-base-url (None when the
        # client did not set one). Routing uses the resolved candidate:
        # that header, then a Grok CLI fingerprint, then the process default.
        # Extras are chosen from the resolved host so OpenAI-target headers
        # cannot ride a Grok request to api.x.ai. Mixed ChatGPT-auth plus
        # Grok signals still withhold extras, even though the ChatGPT branch
        # below sends the request to chatgpt.com.
        custom_upstream_base_url = await _resolve_openai_upstream_base_async(request.headers)
        upstream_base_url = custom_upstream_base_url
        openai_upstream_base_url = self._openai_upstream_from(request, custom_upstream_base_url)
        headers = merge_extra_headers(
            headers,
            self._openai_extra_headers_for_upstream(openai_upstream_base_url),
            upstream_url=custom_upstream_base_url,
            config=self.config,
            provider="openai",
        )
        # Mirror the WS handler: never forward Codex's client-only lite header
        # upstream. OpenAI rejects newer Codex models when it leaks, and the HTTP
        # POST path (unlike the WS path) otherwise forwards request headers verbatim.
        headers = {
            key: value
            for key, value in headers.items()
            if key.lower()
            not in {
                _CODEX_RESPONSES_LITE_HEADER,
                "x-codex-turn-metadata",
            }
        }
        log_outbound_headers(
            forwarder="openai_responses",
            stripped_count=_pre_strip_count_resp,
            request_id=request_id,
        )
        headers, is_chatgpt_auth = _resolve_codex_routing_headers(headers)
        if is_chatgpt_auth:
            client = "codex"
        # Rate limiting
        if self.rate_limiter:
            rate_key = rate_limit_identity(request, headers)
            allowed, wait_seconds = await self.rate_limiter.check_request(rate_key)
            if not allowed:
                await self.metrics.record_rate_limited(provider="openai", source="headroom")
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limited. Retry after {wait_seconds:.1f}s",
                )

        # Budget check
        cost_tracker = self.cost_tracker
        if cost_tracker:
            allowed, remaining = cost_tracker.check_budget()
            if not allowed:
                raise HTTPException(
                    status_code=429,
                    detail=cost_tracker.budget_denial_detail(),
                )
        # Route to correct endpoint based on auth mode.
        # ChatGPT session auth (codex login) uses chatgpt.com, not api.openai.com.
        if is_chatgpt_auth:
            url = codex_responses_http_url()
        else:
            handler_path = (
                _resolve_openai_handler_path(request.headers, handler_path=_OPENAI_RESPONSES_PATH)
                if custom_upstream_base_url is not None
                else "/v1/responses"
            )
            # Reuse the OpenAI-compatible candidate resolved at request entry.
            # In this non-ChatGPT branch it is also the actual upstream, keeping
            # direct routing and header selection aligned.
            url = build_copilot_upstream_url(
                openai_upstream_base_url,
                handler_path,
            )
            url = _append_request_query(url, request.url.query)
        if len(original_body_bytes) > COMPRESSION_BODY_MAX_BYTES:
            outbound_body_bytes = original_body_bytes
            if _ensure_chatgpt_responses_store_false(body, is_chatgpt_auth=is_chatgpt_auth):
                outbound_body_bytes = json.dumps(
                    body, separators=(",", ":"), ensure_ascii=False
                ).encode("utf-8")
            assert self.http_client is not None, "http_client must be initialized"
            upstream_request = self.http_client.build_request(
                request.method, url, headers=headers, content=outbound_body_bytes
            )
            logger.info(
                "[%s] event=compression_passthrough reason=request_body_soft_limit "
                "bytes=%d threshold=%d",
                request_id,
                len(original_body_bytes),
                COMPRESSION_BODY_MAX_BYTES,
            )
            passthrough_provider = (
                "openai"
                if is_chatgpt_auth
                else _openai_outcome_provider(
                    request.method, handler_path, custom_upstream_base_url, openai_upstream_base_url
                )
            )
            return await self.handle_passthrough(
                request,
                openai_upstream_base_url,
                endpoint_name="responses",
                provider=passthrough_provider,
                openai_key_fallback=True,
                _upstream_request=upstream_request,
                _model=model if isinstance(model, str) else "unknown",
                _start_time=start_time,
            )
        from headroom.proxy.helpers import capture_codex_wire_debug

        capture_codex_wire_debug(
            "http_inbound_request",
            request_id=request_id,
            transport="http",
            direction="client_to_headroom",
            method=request.method,
            url=str(request.url),
            headers=dict(request.headers.items()),
            body=body,
            metadata={"path": request.url.path, "stream": stream},
        )
        codex_project = None
        codex_project_root_override = (
            getattr(getattr(self.memory_handler, "config", None), "project_root_override", "")
            or getattr(self.config, "memory_project_root_override", "")
            or None
        )
        if client == "codex":
            codex_project = await CodexProjectContextResolver().resolve_async(
                headers=dict(request.headers),
                body=body,
                project_root_override=codex_project_root_override,
                key_strategy=project_key_strategy_from_config(getattr(self, "config", None)),
            )
            tags["codex_project_context"] = codex_project.reason
            if codex_project.project_key and classify_project(request.headers) is None:
                set_current_project(codex_project.project_key)
        codex_project_scope_required = client == "codex" and (
            is_chatgpt_auth
            or bool(request.headers.get("x-codex-turn-metadata"))
            or "codex" in str(request.headers.get("user-agent") or "").lower()
            or any(
                isinstance(container, dict)
                and isinstance(container.get("client_metadata"), dict)
                and bool(container["client_metadata"].get("thread_id"))
                for container in (
                    body,
                    body.get("response") if isinstance(body.get("response"), dict) else {},
                )
            )
        )
        codex_project_features_allowed = not codex_project_scope_required or bool(
            codex_project
            and (
                codex_project.cwd is not None
                or codex_project.source
                in {
                    "x-headroom-project-id",
                    "x-headroom-cwd",
                    "configured-project-root",
                }
            )
        )
        resolved_project_root_override = codex_project_root_override or (
            str(codex_project.cwd) if codex_project and codex_project.cwd else None
        )
        memory_client = (
            "codex"
            if is_chatgpt_auth
            else (None if request.scope.get("headroom_codex_client_stamped") else client)
        )
        client_declared_response_tools = bool(
            body.get("tools")
        ) or _client_can_receive_memory_tools(memory_client)
        if _ensure_chatgpt_responses_store_false(body, is_chatgpt_auth=is_chatgpt_auth):
            body_mutation_tracker.mark_mutated("chatgpt_store_false")
            logger.info(f"[{request_id}] Responses: forced store=false for ChatGPT auth")
        # Streamed Responses turns do not execute memory tool calls; keep tools off.
        responses_memory_tools_allowed = (
            _allow_responses_memory_tools(is_chatgpt_auth) and not stream
        )
        # Memory tools this proxy injected and runs itself (see chat above).
        responses_server_memory_tool_names: frozenset[str] = frozenset()

        # PR-A6 (P5-50, preps P0-6): session-sticky `OpenAI-Beta` merge
        # for /v1/responses. Compute a session_id off the same store the
        # chat handler uses so multi-endpoint clients within one
        # conversation share the sticky-token set.
        _responses_session_id = self.session_tracker_store.compute_session_id(
            request, model, messages
        )
        await bind_http_file_session(self, request)
        from headroom.proxy.helpers import (
            get_session_beta_tracker as _get_session_beta_tracker_resp,
        )
        from headroom.proxy.helpers import (
            log_beta_header_merge as _log_beta_header_merge_resp,
        )

        _client_resp_beta = headers.get("openai-beta")
        _client_resp_beta_count = (
            len([t for t in (_client_resp_beta or "").split(",") if t.strip()])
            if _client_resp_beta
            else 0
        )
        _sticky_resp_beta = _get_session_beta_tracker_resp().record_and_get_sticky_betas(
            provider="openai",
            session_id=_responses_session_id,
            client_value=_client_resp_beta,
        )
        _sticky_resp_beta_count = (
            len([t for t in _sticky_resp_beta.split(",") if t.strip()]) if _sticky_resp_beta else 0
        )
        if _sticky_resp_beta and _sticky_resp_beta != (_client_resp_beta or ""):
            headers["openai-beta"] = _sticky_resp_beta
        _log_beta_header_merge_resp(
            provider="openai",
            session_id=_responses_session_id,
            client_betas_count=_client_resp_beta_count,
            sticky_betas_count=_sticky_resp_beta_count,
            headroom_added=[],
            request_id=request_id,
        )

        # Memory: Get user ID when memory is enabled. Reads `request.headers`
        # directly because `headers` was stripped of `x-headroom-*` (PR-A5).
        memory_user_id: str | None = None
        memory_request_ctx = None
        if self.memory_handler and codex_project_features_allowed:
            memory_user_id = resolve_memory_identity(request)
            from headroom.memory.storage_router import (
                RequestContext as _MemRequestContext,
            )
            from headroom.memory.storage_router import (
                extract_system_prompt as _extract_sys_prompt,
            )

            memory_request_ctx = _MemRequestContext(
                headers=dict(request.headers),
                system_prompt=_extract_sys_prompt(body),
                base_user_id=memory_user_id,
                project_root_override=resolved_project_root_override,
                key_strategy=project_key_strategy_from_config(getattr(self, "config", None)),
            )

        # The shared learner cannot isolate project state. Scoped Codex turns
        # skip learning until a project-scoped learner is available.
        if not codex_project_scope_required and (
            codex_project is None or codex_project.reason == "metadata_missing"
        ):
            await self._observe_openai_responses_traffic(
                body,
                request_id=request_id,
                request_context=memory_request_ctx,
            )

        # Token counting on converted messages (offloaded off the event loop — GH #1701)
        tokenizer, original_tokens = await self._count_tokens_offloaded(model, messages)
        # Messages-only count, preserved for the output shaper's turn/size
        # classifier: the accounting pair below may widen original_tokens by
        # the tools schema after compression, and shaper strata must not
        # shift when it does.
        message_input_tokens = original_tokens

        if self.rate_limiter:
            allowed, wait_seconds = await self.rate_limiter.check_tokens(rate_key, original_tokens)
            if not allowed:
                await self.metrics.record_rate_limited(provider="openai")
                raise HTTPException(
                    status_code=429,
                    detail=f"Token rate limited. Retry after {wait_seconds:.1f}s",
                )

        # Defaults below feed downstream telemetry and memory injection.
        # If optimization remains enabled, the Responses payload is compressed
        # later through `_compress_openai_responses_payload`.
        optimized_messages = messages
        optimized_tokens = original_tokens
        tokens_saved = 0
        # Eligible-only denominator for the active compression ratio.
        # Populated by `_compress_openai_responses_payload` if it runs;
        # stays 0 on bypass / passthrough paths so we don't fabricate a
        # denominator we haven't earned.
        attempted_input_tokens = 0
        transforms_applied: list[str] = []
        optimization_latency = (time.time() - start_time) * 1000

        # Memory: inject context and tools for Responses API requests.
        # Gated on MemoryDecision — uniformly respects bypass across all
        # five injection sites. The Responses path is the only one that
        # injects BEFORE compression today (sites 1/2/3 inject after);
        # bringing this into alignment is queued as a follow-up
        # (FUTURE: move context injection to post-compression for
        # uniform "memory text rides uncompressed across all
        # handlers" semantics — separate PR with cache-stability tests).
        from headroom.proxy.helpers import get_memory_injection_mode
        from headroom.proxy.memory_decision import MemoryDecision
        from headroom.proxy.memory_query import MemoryQuery

        responses_memory_decision = MemoryDecision.decide(
            headers=request.headers,
            memory_handler=self.memory_handler if codex_project_features_allowed else None,
            memory_user_id=memory_user_id,
            mode_name=get_memory_injection_mode(),
        )
        responses_memory_decision.apply_to_tags(tags)
        if not codex_project_features_allowed:
            tags["memory_skip_reason"] = "project_unresolved"
        if responses_memory_decision.inject:
            try:
                # Memory context now routes exclusively to the live-zone tail
                # (latest non-frozen user item). Instructions are part of the
                # cache hot zone and must never be mutated — invariant I2.
                # See REALIGNMENT/03-phase-A-lockdown.md PR-A2.
                if self.memory_handler.config.inject_context and is_cache_mode(
                    getattr(getattr(self, "config", None), "mode", "token")
                ):
                    from headroom.proxy.helpers import log_memory_injection

                    tags["memory_skip_reason"] = "cache_mode"
                    log_memory_injection(
                        request_id=request_id,
                        session_id=None,
                        decision="skipped_cache_mode",
                        bytes_injected=0,
                        query=extract_user_query(optimized_messages) or "",
                        tags=tags,
                    )
                elif (
                    self.memory_handler.config.inject_context
                    and isinstance(body.get("input"), list)
                    and not (
                        body["input"]
                        and isinstance(body["input"][-1], dict)
                        and body["input"][-1].get("role") == "user"
                    )
                ):
                    # Live-zone tail only, as on Chat Completions (#4680): when
                    # the input ends with a function call and its output, the
                    # latest user item is an older turn the provider has already
                    # cached. Skip the search, so nothing is retrieved, marked
                    # as accessed, or appended inside a cached prefix.
                    from headroom.proxy.helpers import log_memory_injection

                    log_memory_injection(
                        request_id=request_id,
                        session_id=None,
                        decision="no_eligible_user_item",
                        bytes_injected=0,
                        query=None,
                    )
                elif self.memory_handler.config.inject_context:
                    try:
                        memory_context = await asyncio.wait_for(
                            self.memory_handler.search_and_format_context(
                                memory_user_id,
                                optimized_messages,
                                request_context=memory_request_ctx,
                                query=MemoryQuery.from_messages(optimized_messages),
                            ),
                            timeout=RESPONSES_CONTEXT_SEARCH_TIMEOUT_SECONDS,
                        )
                    except asyncio.TimeoutError:
                        memory_context = None
                        logger.info(
                            f"[{request_id}] Memory context lookup exceeded "
                            f"{RESPONSES_CONTEXT_SEARCH_TIMEOUT_SECONDS:.1f}s; continuing without it"
                        )
                    except Exception as e:
                        memory_context = None
                        logger.warning(
                            f"[{request_id}] Memory context lookup failed: {e}; continuing without it"
                        )
                    if memory_context:
                        from headroom.proxy.helpers import (
                            append_text_to_latest_user_input_item,
                            get_memory_injection_mode,
                            log_memory_injection,
                        )

                        injection_mode = get_memory_injection_mode()
                        user_query = extract_user_query(optimized_messages) or ""
                        if injection_mode == "disabled":
                            log_memory_injection(
                                request_id=request_id,
                                session_id=None,
                                decision="skipped_disabled",
                                bytes_injected=0,
                                query=user_query,
                            )
                        else:
                            # Route into body["input"] (the canonical Responses API
                            # field) targeting the latest user item's first text
                            # block. body["instructions"] (cache hot zone) is left
                            # untouched.
                            current_input = body.get("input")
                            if isinstance(current_input, str):
                                # String input: append to it. The string IS the
                                # latest user content; appending here is the
                                # equivalent of the live-zone tail.
                                body["input"] = (
                                    current_input + "\n\n" + memory_context
                                    if current_input
                                    else memory_context
                                )
                                body_mutation_tracker.mark_mutated("responses_memory_context")
                                log_memory_injection(
                                    request_id=request_id,
                                    session_id=None,
                                    decision="injected_live_zone_tail_string",
                                    bytes_injected=len(memory_context),
                                    query=user_query,
                                    tags=tags,
                                )
                            elif isinstance(current_input, list):
                                new_input, bytes_appended = append_text_to_latest_user_input_item(
                                    current_input, memory_context
                                )
                                if bytes_appended > 0:
                                    body["input"] = new_input
                                    body_mutation_tracker.mark_mutated("responses_memory_context")
                                    log_memory_injection(
                                        request_id=request_id,
                                        session_id=None,
                                        decision="injected_live_zone_tail",
                                        bytes_injected=bytes_appended,
                                        query=user_query,
                                        tags=tags,
                                    )
                                else:
                                    log_memory_injection(
                                        request_id=request_id,
                                        session_id=None,
                                        decision="no_eligible_user_item",
                                        bytes_injected=0,
                                        query=user_query,
                                    )
                            else:
                                log_memory_injection(
                                    request_id=request_id,
                                    session_id=None,
                                    decision="no_input_field",
                                    bytes_injected=0,
                                    query=user_query,
                                )

                # Inject memory tools (Responses API format) — PR-A7 (P0-6).
                # Pre-convert the Chat-Completions schema to Responses API
                # format BEFORE handing to the sticky tracker so the
                # canonical bytes pinned in turn 1 already reflect the
                # exact bytes that will hit the wire.
                from headroom.proxy.helpers import (
                    apply_session_sticky_memory_tools as _apply_sticky_mem_tools_resp,
                )

                memory_tool_defs_chat = (
                    self.memory_handler.compute_memory_tool_definitions("openai")
                    if self.memory_handler.config.inject_tools and responses_memory_tools_allowed
                    else []
                )
                memory_tool_defs_responses: list[dict[str, Any]] = []
                for t in memory_tool_defs_chat:
                    if t.get("type") == "function" and "function" in t:
                        fn = t["function"]
                        memory_tool_defs_responses.append(
                            {
                                "type": "function",
                                "name": fn.get("name"),
                                "description": fn.get("description", ""),
                                "parameters": fn.get("parameters", {}),
                            }
                        )
                    else:
                        memory_tool_defs_responses.append(t)

                if responses_memory_tools_allowed:
                    client_resp_tools = body.get("tools") or []
                    resp_tools, mem_tools_injected = _apply_sticky_mem_tools_resp(
                        provider="openai",
                        session_id=_responses_session_id,
                        request_id=request_id,
                        existing_tools=client_resp_tools,
                        memory_tools_to_inject=memory_tool_defs_responses,
                        inject_this_turn=bool(self.memory_handler.config.inject_tools),
                        client_declared_tools=client_declared_response_tools,
                    )
                    if mem_tools_injected:
                        from headroom.proxy.memory_handler import server_memory_tool_names

                        responses_server_memory_tool_names = server_memory_tool_names(
                            resp_tools, client_resp_tools
                        )
                        body["tools"] = resp_tools
                        include = body.get("include")
                        if isinstance(include, list):
                            if "reasoning.encrypted_content" not in include:
                                body["include"] = [*include, "reasoning.encrypted_content"]
                        elif include is None:
                            body["include"] = ["reasoning.encrypted_content"]
                        body_mutation_tracker.mark_mutated("responses_memory_tools")
                        logger.info(
                            f"[{request_id}] Memory: Injected memory tools (openai/responses)"
                        )
            except Exception as e:
                logger.warning(f"[{request_id}] Memory injection failed (responses): {e!r}")
        elif self.memory_handler and memory_user_id and _bypass:
            logger.info(
                "[%s] Responses memory passthrough reason=bypass_header",
                request_id,
            )

        # /v1/responses is OpenAI-specific (Codex) — always routes direct.
        # LiteLLM/AnyLLM backends use /v1/chat/completions or /v1/messages.
        if self.anthropic_backend is not None:
            logger.debug(
                f"[{request_id}] /v1/responses always routes to OpenAI direct "
                f"(backend '{self.anthropic_backend.name}' not used for Responses API)"
            )

        # Responses re-sends the whole transcript every turn and the router
        # recompresses all of it, so ``tokens_saved`` below is the running
        # total for the CONVERSATION, not for this turn. Carrying the key and
        # the total lets the funnel count each removed token once instead of
        # once per remaining turn (see ``conversation_savings``). Derived
        # before compression so a rewritten first user message cannot move the
        # key mid-conversation. Left None when compression did not run: a
        # bypassed turn saves nothing and must not reset the running total.
        # ``savings_conversation_key`` is None without an explicit conversation
        # id (a body id, a session header) or when the body carries
        # ``previous_response_id``/``conversation`` (incremental input against
        # server-side state); the funnel then books per request.
        responses_conversation_key: str | None = None
        _pre_compression_conversation_key = savings_conversation_key(
            body, session_id=_responses_session_header(request.headers)
        )
        # Turn hooks get the conversation on incremental bodies too.
        _turn_conversation = turn_conversation_key(
            body, session_id=_responses_session_header(request.headers)
        )

        _ccr_response_handler = getattr(self, "ccr_response_handler", None)
        _ccr_handler_config = getattr(_ccr_response_handler, "config", None)
        _ccr_response_handler_enabled = bool(
            _ccr_response_handler and getattr(_ccr_handler_config, "enabled", True)
        )

        def _adds_retrieval_tool(candidate: dict[str, Any]) -> bool:
            """Whether ``candidate`` gets ``headroom_retrieve`` added below.

            It stays resident for the session so the tools array is
            byte-stable. A streaming call to it is withheld from the client
            and answered in a continuation round, which resends the whole
            input: a turn that names a stored response (previous_response_id /
            conversation) cannot be continued that way. Codex's code-mode-only
            models (gpt-6.x) send no tools array, only an `additional_tools`
            input item of `namespace` groups: they get the tool as a top-level
            function beside it. A body with no tools at all is not handed one,
            and a handler allowed no retrieval rounds cannot answer the tool.
            """
            items = candidate.get("input")
            return bool(
                getattr(self.config, "ccr_inject_tool", True)
                and _ccr_response_handler_enabled
                and getattr(_ccr_handler_config, "max_retrieval_rounds", 0) > 0
                and codex_project_features_allowed
                and isinstance(items, list)
                and isinstance(candidate.get("tools") or [], list)
                and (
                    candidate.get("tools")
                    or any(
                        isinstance(item, dict) and item.get("type") == "additional_tools"
                        for item in items
                    )
                )
                and not candidate.get("previous_response_id")
                and not candidate.get("conversation")
            )

        # The standalone Rust proxy has native /v1/responses item handling,
        # but the default CLI runtime is this Python proxy. Compress the
        # Python runtime path here by extracting mutable Responses text into
        # CompressionUnits and routing them through ContentRouter. Policy
        # gating already happened upstream (auth_mode classify,
        # CompressionPolicy resolve at request entry).
        if self.config.optimize and not _bypass:
            # Pre-compression tools reference: the compression pass is
            # copy-on-write on the payload, so this still points at the
            # original schemas after `body` is rebound below.
            _tools_before = body.get("tools")
            try:
                (
                    body,
                    _modified,
                    _tokens_saved,
                    _transforms,
                    _reason,
                    _bytes_before,
                    _bytes_after,
                    _attempted_tokens,
                    _compression_timing,
                ) = await self._compress_openai_responses_payload_in_executor(
                    body,
                    model=model,
                    request_id=request_id,
                    client=client,
                    savings_tags=tags,
                    conversation=_turn_conversation,
                    keep_tool_schemas=is_identified_codex_client(
                        request.headers,
                        stamped=bool(request.scope.get("headroom_codex_client_stamped")),
                    ),
                    output_arm_key=_output_arm_key,
                    # tokens_saved is subtracted from original_tokens, which
                    # was counted with `tokenizer` (#5037).
                    token_counter=tokenizer,
                    adds_retrieval_tool=_adds_retrieval_tool,
                )
                attempted_input_tokens = int(_attempted_tokens)
                if _transforms:
                    # Record transform labels even when the payload bytes are
                    # unchanged: control-arm output-shaper labels
                    # (output_shaper:control:*) must reach the outcome ledger
                    # for A/B baseline accounting.
                    transforms_applied = [*_transforms, *list(transforms_applied)]
                if _modified:
                    body_mutation_tracker.mark_mutated("responses_compression")
                    tokens_saved = int(_tokens_saved)
                    # tokens_saved includes tool schema/desc compaction, which
                    # is measured against the tools array — content the
                    # messages-only original_tokens count above never
                    # included. Fold the tools schema into the pair so it
                    # stays coherent (original - optimized == saved, savings
                    # rate <= 100%); without this, schema-heavy turns clamp
                    # optimized to 0 and record rates above 100%.
                    if _tools_before:
                        original_tokens += await asyncio.to_thread(
                            tokenizer.count_text, _json_debug_dumps(_tools_before)
                        )
                    responses_conversation_key = _pre_compression_conversation_key
                    optimized_tokens = max(0, original_tokens - tokens_saved)
                    logger.info(
                        "[%s] /v1/responses compressed %d→%d bytes "
                        "(%d tokens saved, auth_mode=%s, transforms=%s)",
                        request_id,
                        _bytes_before,
                        _bytes_after,
                        tokens_saved,
                        auth_mode.value,
                        transforms_applied,
                    )
                else:
                    logger.info(
                        "[%s] /v1/responses compression passthrough "
                        "reason=%s bytes=%d auth_mode=%s model=%s",
                        request_id,
                        _reason or "no_compression",
                        _bytes_before,
                        auth_mode.value,
                        safe_id(model or "unknown"),
                    )
            except Exception as _e:
                _http_body_bytes = len(json.dumps(body).encode("utf-8", errors="replace"))
                logger.warning(
                    f"[{request_id}] /v1/responses compression failed "
                    f"(bytes={_http_body_bytes}): {type(_e).__name__}: {_e}"
                )
                # Fail-closed protection (default): refuse to forward
                # oversized requests after compression failure. Same
                # decision matrix and override env var as the WS path
                # (HEADROOM_WS_FAIL_OPEN_ON_COMPRESSION_FAILURE) — see
                # helpers.decide_compression_failure_action.
                from headroom.proxy.helpers import (
                    decide_compression_failure_action,
                )

                _http_action = decide_compression_failure_action(
                    _e,
                    _http_body_bytes,
                    client=client,
                )
                if _http_action.refuse:
                    logger.error(
                        "[%s] /v1/responses REFUSING to forward request "
                        "after compression failure (reason=%s, bytes=%d); "
                        "returning HTTP 413 so the client can compact "
                        "context and retry. To restore legacy passthrough "
                        "behaviour set "
                        "HEADROOM_WS_FAIL_OPEN_ON_COMPRESSION_FAILURE=1.",
                        request_id,
                        _http_action.reason,
                        _http_action.frame_bytes,
                    )
                    raise HTTPException(
                        status_code=413,
                        detail={
                            "error": {
                                "type": "compression_refused",
                                "message": (
                                    f"headroom: compression "
                                    f"{_http_action.reason} on a "
                                    f"{_http_body_bytes}-byte request "
                                    "— please compact context and retry."
                                ),
                            }
                        },
                    ) from _e

        if not _bypass:
            _shape_result = _shape_openai_responses_for_output(
                body,
                input_tokens=message_input_tokens,
                model=str(model or ""),
                conversation_key=_output_arm_key,
                output_shaper_enabled=(shaper_enabled_for(getattr(self, "config", None))),
                # One request, one outcome: safe to credit a turn an extension
                # steered (Kiro puts the block in the user turn).
                credit_input_steering=True,
            )
            _append_unique_transforms(transforms_applied, _shape_result.labels)
            if _shape_result.changed:
                body_mutation_tracker.mark_mutated("responses_output_shaping")
                logger.info(
                    "[%s] /v1/responses output shaping labels=%s",
                    request_id,
                    _shape_result.labels,
                )

            capture_codex_wire_debug(
                "http_upstream_request",
                request_id=request_id,
                transport="http",
                direction="headroom_to_upstream",
                method="POST",
                url=url,
                headers=headers,
                body=body,
                metadata={
                    "path": request.url.path,
                    "stream": stream,
                    "auth_mode": auth_mode.value,
                    "is_chatgpt_auth": is_chatgpt_auth,
                    "tokens_saved": tokens_saved,
                    "transforms_applied": transforms_applied,
                },
            )

        # Waste-signal detection for the Responses path (#820). The transform
        # pipeline never runs here (compression goes through CompressionUnits),
        # so parse a telemetry-only message conversion directly, behind the
        # same >100 saved-token gate as TransformPipeline.apply and the same
        # 100k-token limit, plus a body-byte cap: this text is untrusted and
        # the parse must stay bounded however large the request is.
        #
        # Off the event loop: parse_messages tokenizes, scans and hashes the
        # whole re-sent conversation (~40 ms/MB), and Codex re-sends multi-MB
        # inputs every turn. Inline, that stalled every other in-flight
        # request on the process for the duration of a statistic.
        waste_signals_dict: dict[str, int] | None = None
        if tokens_saved > 100:
            try:
                from headroom.parser import MAX_WASTE_SIGNAL_BODY_BYTES, parse_messages
                from headroom.transforms.pipeline import MAX_WASTE_SIGNAL_DETECTION_TOKENS

                if len(original_body_bytes) <= MAX_WASTE_SIGNAL_BODY_BYTES:

                    def _responses_waste_signals() -> dict[str, int] | None:
                        waste_messages = _responses_input_to_waste_messages(
                            instructions, input_data
                        )
                        if (
                            tokenizer.count_messages(waste_messages)
                            > MAX_WASTE_SIGNAL_DETECTION_TOKENS
                        ):
                            return None
                        _, _, _waste = parse_messages(waste_messages, tokenizer)
                        return _waste.to_dict() if _waste.total() > 0 else None

                    waste_signals_dict = await asyncio.to_thread(_responses_waste_signals)
            except Exception as exc:
                logger.debug(
                    "[%s] /v1/responses waste-signal detection skipped: %s",
                    request_id,
                    describe_exception(exc),
                )

        client_response_tools = body.get("tools")
        responses_retrieval_eligible = not _bypass and _adds_retrieval_tool(body)
        responses_ccr_tool_injected = False
        if responses_retrieval_eligible:
            from headroom.proxy.helpers import (
                apply_session_sticky_ccr_tool,
                history_references_ccr_tool,
            )

            _resp_tools, responses_ccr_tool_injected = apply_session_sticky_ccr_tool(
                provider="openai_responses",
                session_id=_responses_session_id,
                request_id=request_id,
                existing_tools=client_response_tools,
                has_compressed_content_this_turn=body_carries_ccr_marker(body.get("input")),
                history_has_ccr_reference=history_references_ccr_tool(body.get("input")),
                allow_eager=bool(getattr(self.config, "optimize", False)),
            )
            if responses_ccr_tool_injected:
                body["tools"] = _resp_tools
                body_mutation_tracker.mark_mutated("responses_ccr_tool")
        serve_responses_retrieval_in_stream = stream and responses_ccr_tool_injected
        if (
            body.get("store") is False
            and not _bypass
            and (responses_ccr_tool_injected or has_ccr_retrieve_tool(client_response_tools))
        ):
            # A continuation replays this round's reasoning, which an unstored
            # response can carry only encrypted.
            include = body.get("include")
            if include is None:
                body["include"] = ["reasoning.encrypted_content"]
                body_mutation_tracker.mark_mutated("responses_ccr_encrypted_reasoning")
            elif isinstance(include, list) and "reasoning.encrypted_content" not in include:
                body["include"] = [*include, "reasoning.encrypted_content"]
                body_mutation_tracker.mark_mutated("responses_ccr_encrypted_reasoning")

        # A client that declares headroom_retrieve itself (not one this proxy
        # injected) gets the older treatment: a buffered stream:false upstream
        # call so retrieval can be resolved server-side, then a minimal SSE
        # stream reconstructed for the client. Mirrors AnthropicHandler's
        # buffered_stream_ccr decision.
        buffered_stream_ccr = _should_buffer_openai_responses_stream_ccr(
            stream=stream,
            ccr_response_handler_enabled=(
                _ccr_response_handler_enabled and codex_project_features_allowed
            ),
            tools=client_response_tools,
            is_chatgpt_auth=is_chatgpt_auth,
            upstream_base_url=upstream_base_url,
        )
        if buffered_stream_ccr:
            if body.get("stream") is not False:
                body["stream"] = False
                body_mutation_tracker.mark_mutated("ccr_streaming_retrieve_buffered_non_stream")
            # Same contradiction as the Anthropic path: the body now asks for a
            # non-streaming reply while the client's Accept still says SSE. This
            # handler serves GitHub Copilot (see apply_copilot_api_auth below),
            # whose gateway is one of the strict ones (#3078).
            _accept_key = next((k for k in headers if k.lower() == "accept"), "accept")
            headers[_accept_key] = "application/json"
            logger.info(
                f"[{request_id}] CCR: stream:true /v1/responses request has "
                "headroom_retrieve available; using buffered stream:false "
                "upstream request for server-side retrieval handling"
            )

        # Per-item original/sent counts against this conversation's previous
        # request, in Headroom's tokenizer (headroom.proxy.savings). ORIGINAL
        # is the client's bytes, before memory, compression or shaping; SENT is
        # the body forwarded below. All of it runs off the event loop: it
        # decodes, serializes and tokenizes the whole transcript. Skipped for
        # incremental bodies (previous_response_id / conversation): the
        # provider bills context they do not carry. It covers the first
        # upstream call only; continuations and re-drives are the wiring's to
        # mark as estimated. The outcome funnel settles it (ItemLedger.settle).
        savings_measure = None
        if not (body.get("previous_response_id") or body.get("conversation")):

            def _measure_items() -> ItemMeasure:
                original = responses_items(json.loads(original_body_bytes))
                return get_item_ledger().measure(
                    prefix_key(_pre_compression_conversation_key, model, original),
                    original,
                    responses_items(body),
                    tokenizer.count_text,
                )

            try:
                savings_measure = await asyncio.to_thread(_measure_items)
            except Exception as exc:  # noqa: BLE001 - telemetry must never break a request
                logger.warning(
                    "[%s] savings item measurement skipped: %s",
                    request_id,
                    describe_exception(exc),
                )

        try:
            if stream and not buffered_stream_ccr:
                # Streaming for Responses API uses semantic events
                return await self._stream_response(
                    url,
                    headers,
                    body,
                    "openai",
                    model,
                    request_id,
                    original_tokens,
                    optimized_tokens,
                    tokens_saved,
                    transforms_applied,
                    tags,
                    optimization_latency,
                    memory_user_id=memory_user_id,
                    memory_request_ctx=memory_request_ctx,
                    original_body_bytes=original_body_bytes,
                    body_mutated=body_mutation_tracker.mutated,
                    mutation_reasons=body_mutation_tracker.reasons,
                    waste_signals=waste_signals_dict,
                    conversation_key=responses_conversation_key,
                    conversation_tokens_saved=tokens_saved,
                    savings_measure=savings_measure,
                    output_arm_key=_output_arm_key,
                    serve_ccr_retrieval=serve_responses_retrieval_in_stream,
                )
            else:

                async def _buffered_ccr_operation():
                    nonlocal headers
                    headers = await apply_copilot_api_auth(headers, url=url)
                    headers = apply_openai_api_key_fallback(
                        headers,
                        upstream_url=url,
                        config=self.config,
                        request_id=request_id,
                    )
                    response = await self._retry_request(
                        "POST",
                        url,
                        headers,
                        body,
                        original_body_bytes=original_body_bytes,
                        body_mutated=body_mutation_tracker.mutated,
                        mutation_reasons=body_mutation_tracker.reasons,
                        request_id=request_id,
                        forwarder_name="openai_responses",
                        path_for_log=url,
                    )
                    _response_body_for_debug: Any = None
                    _response_raw_for_debug: str | None = None
                    try:
                        _response_body_for_debug = response.json()
                    except Exception:
                        try:
                            _response_raw_for_debug = response.text[:200_000]
                        except Exception:
                            _response_raw_for_debug = None
                    capture_codex_wire_debug(
                        "http_upstream_response",
                        request_id=request_id,
                        transport="http",
                        direction="upstream_to_headroom",
                        method="POST",
                        url=url,
                        headers=dict(response.headers),
                        body=_response_body_for_debug,
                        raw_text=_response_raw_for_debug,
                        status_code=response.status_code,
                        metadata={"stream": stream, "auth_mode": auth_mode.value},
                    )
                    # Turn hooks, response side. `_compress_openai_responses_payload`
                    # already runs `run_request_hooks` for this surface, so without
                    # this block a hook could shrink a Responses turn and then never
                    # be asked to resolve what the model did about it — a deferral
                    # with no reload, which strands the model's call at a client
                    # that has no such tool. Mirrors the chat-completions wiring in
                    # `handle_openai_chat`; buffered path only, for the same reason
                    # CCR forces `stream:false` above: you cannot re-drive a turn
                    # whose bytes are already flowing.
                    from headroom.proxy.turn_hooks import (
                        TurnContext as _RespTurnContext,
                    )
                    from headroom.proxy.turn_hooks import (
                        registered_turn_hooks as _resp_registered_hooks,
                    )
                    from headroom.proxy.turn_hooks import (
                        run_response_hooks as _run_resp_hooks,
                    )

                    # Tokens the hook's own re-drives cost. Stays at zero unless a
                    # hook actually calls the model again.
                    _resp_hook_usage = TurnHookUsage()

                    if _resp_registered_hooks() and response.status_code == 200:
                        try:
                            _resp_hook_json = response.json()
                        except (ValueError, json.JSONDecodeError):
                            _resp_hook_json = None
                        if isinstance(_resp_hook_json, dict):
                            # The Responses API names the turn's items `input`;
                            # fall back to `messages` so an OpenAI-compatible
                            # upstream that accepts either still round-trips.
                            _resp_hook_usage.record(_resp_hook_json, **RESPONSES_USAGE_KEYS)
                            _resp_key = "input" if body.get("input") is not None else "messages"
                            _resp_hook_ctx = _RespTurnContext(
                                provider="openai",
                                model=str(model),
                                messages=body.get(_resp_key) or [],
                                tools=body.get("tools"),
                                config=self.config,
                                tags=tags,
                                conversation=_turn_conversation,
                            )

                            async def _resp_hook_call_model(
                                _items: list[dict[str, Any]],
                                _key: str = _resp_key,
                            ) -> dict[str, Any]:
                                # Re-drive with the hook's items. Tools may also
                                # have grown (a reload makes resolved schemas
                                # callable), so send those back too.
                                body[_key] = _items
                                if _resp_hook_ctx.tools is not None:
                                    body["tools"] = _resp_hook_ctx.tools
                                _rr = await self._retry_request(
                                    "POST",
                                    url,
                                    headers,
                                    body,
                                    request_id=request_id,
                                    forwarder_name="openai_responses_turn_hook",
                                    path_for_log=url,
                                )
                                _rr_json = _rr.json()
                                _resp_hook_usage.record(_rr_json, **RESPONSES_USAGE_KEYS)
                                return _rr_json

                            # A re-drive rewrites body[input]/body[tools] so the
                            # next upstream call carries the hook's items. Put
                            # the client's turn back afterwards: everything below
                            # — CCR's `_responses_input_to_items(body["input"])`,
                            # usage accounting, observability — is describing the
                            # request the client actually made, not the proxy's
                            # internal detour. Without this, a turn that both
                            # reloaded a tool and hit CCR retrieval would hand
                            # CCR the hook's synthetic items.
                            _resp_body_input = body.get(_resp_key)
                            _resp_body_tools = body.get("tools")
                            try:
                                _resp_hook_final = await _run_resp_hooks(
                                    _resp_hook_ctx, _resp_hook_json, _resp_hook_call_model
                                )
                            finally:
                                if _resp_body_input is not None:
                                    body[_resp_key] = _resp_body_input
                                if _resp_body_tools is not None:
                                    body["tools"] = _resp_body_tools
                            # Drop whichever response the usage block below reads.
                            _resp_hook_usage.settle(_resp_hook_final)
                            if _resp_hook_final is not _resp_hook_json:
                                response = httpx.Response(
                                    status_code=200,
                                    headers={
                                        k: v
                                        for k, v in response.headers.items()
                                        if k.lower() not in ("content-encoding", "content-length")
                                    },
                                    content=json.dumps(_resp_hook_final).encode(),
                                )

                    total_latency = (time.time() - start_time) * 1000

                    # Some OpenAI-compatible upstreams answer a ``stream: false``
                    # request with a valid 200 SSE body carrying Responses API
                    # events (#2613). Reassemble the terminal response JSON so
                    # the buffered path keeps working — previously
                    # ``response.json()`` raised JSONDecodeError past the
                    # narrow usage-extraction catch below and the successful
                    # upstream reply surfaced as a 502 proxy_error.
                    upstream_content_type = response.headers.get("content-type", "")
                    if (
                        response.status_code == 200
                        and "text/event-stream" in upstream_content_type.lower()
                    ):
                        completed_json = _openai_responses_from_sse(response.text)
                        if completed_json is None:
                            # No terminal event to adapt — forward the
                            # successful upstream body unchanged rather than
                            # fabricating a 502.
                            return Response(
                                content=response.content,
                                status_code=response.status_code,
                                headers=_sanitize_forwarded_response_headers(response.headers),
                            )
                        adapted_headers = {
                            k: v
                            for k, v in response.headers.items()
                            if k.lower()
                            not in (
                                "content-type",
                                "content-length",
                                "content-encoding",
                                "transfer-encoding",
                            )
                        }
                        response = httpx.Response(
                            status_code=response.status_code,
                            content=json.dumps(completed_json).encode(),
                            headers={**adapted_headers, "content-type": "application/json"},
                        )

                    # Bound here so the RequestOutcome emit below can never hit an
                    # unbound name on an except or early-exit path — an accounting
                    # field must not be able to 500 a live request.
                    _thinking = ThinkingTokens()
                    total_input_tokens = original_tokens  # fallback
                    output_tokens = 0
                    cache_read_tokens = 0
                    details: Any = None
                    resp_json = None
                    try:
                        resp_json = response.json()
                        usage = resp_json.get("usage", {})

                        total_input_tokens = usage_int(
                            usage.get("input_tokens"),
                            original_tokens,
                        )
                        output_tokens = usage_int(usage.get("output_tokens"))
                        _thinking = extract_from_usage(usage)
                        details = usage.get("input_tokens_details")
                        if isinstance(details, dict):
                            cache_read_tokens = usage_int(details.get("cached_tokens"))
                    except (
                        json.JSONDecodeError,
                        ValueError,
                        KeyError,
                        TypeError,
                        AttributeError,
                    ) as e:
                        logger.debug(
                            f"[{request_id}] Failed to extract cached tokens from OpenAI passthrough response: {e}"
                        )

                    # Add what the hook's re-drives cost. The usage read above
                    # describes the last upstream call; a hook that re-drove the
                    # model made earlier ones that were just as billed. Leaving
                    # them out lets a token-saving feature hide its own overhead,
                    # so cost and savings both read better than they are.
                    if _resp_hook_usage.extra_calls:
                        total_input_tokens += _resp_hook_usage.input_tokens
                        output_tokens += _resp_hook_usage.output_tokens
                        cache_read_tokens += _resp_hook_usage.cache_read_tokens
                        logger.debug(
                            f"[{request_id}] turn hook: {_resp_hook_usage.extra_calls} unaccounted call(s): "
                            f"+{_resp_hook_usage.input_tokens} in / "
                            f"+{_resp_hook_usage.output_tokens} out"
                        )

                    # CCR Response Handling: intercept headroom_retrieve tool
                    # calls server-side so a Responses API function_call the
                    # downstream caller can't resolve (e.g. Strands, or a
                    # buffered-stream request) never reaches the client. Mirrors
                    # the chat-completions backend-path block (handle_openai_chat
                    # ~2775-2848), adapted for the Responses API's flat
                    # function_call / output[] shape instead of Messages API
                    # tool_calls. Runs before memory tool handling below so a
                    # retrieve call never gets treated as an unresolved tool_call
                    # by the memory-tool branch.
                    if (
                        _ccr_response_handler
                        and resp_json
                        and response.status_code == 200
                        and _ccr_response_handler.has_ccr_tool_calls(resp_json, "openai_responses")
                    ):
                        logger.info(
                            f"[{request_id}] CCR: Detected retrieval tool call (responses), handling..."
                        )

                        async def api_call_fn(
                            items: list[dict[str, Any]],
                            tls: list[dict[str, Any]] | None,
                        ) -> dict[str, Any]:
                            if body.get("store") is False:
                                # This turn's unstored reasoning replays only
                                # encrypted; the client's own input is kept.
                                sent = len(_responses_input_to_items(body.get("input")))
                                items = [
                                    *items[:sent],
                                    *_responses_stateless_output_items(items[sent:]),
                                ]
                            continuation_body = {**body, "input": items}
                            if tls is not None:
                                continuation_body["tools"] = tls
                            # Fresh stateless continuation: resend the full
                            # item history rather than chaining through
                            # previous_response_id, matching how
                            # CCRResponseHandler accumulates `current_messages`
                            # for every other provider. `body["stream"]` is
                            # left as-is: for a buffered_stream_ccr request it
                            # was already forced False above, and continuations
                            # must stay non-streaming so this handler (not
                            # `_stream_response`) can parse the JSON reply.
                            continuation_body.pop("previous_response_id", None)
                            continuation_body["stream"] = False

                            continuation_headers = {
                                k: v
                                for k, v in headers.items()
                                if k.lower()
                                not in (
                                    "content-encoding",
                                    "transfer-encoding",
                                    "accept-encoding",
                                    "content-length",
                                )
                            }
                            logger.info(
                                f"[{request_id}] CCR: Issuing Responses continuation "
                                f"({len(items)} input items)"
                            )
                            cont_response = await self._retry_request(
                                "POST",
                                url,
                                continuation_headers,
                                continuation_body,
                                request_id=request_id,
                                forwarder_name="openai_responses_ccr_continuation",
                                path_for_log=url,
                            )
                            return cont_response.json()

                        try:
                            final_resp_json = await _ccr_response_handler.handle_response(
                                resp_json,
                                _responses_input_to_items(body.get("input")),
                                body.get("tools"),
                                api_call_fn,
                                provider="openai_responses",
                                answer_client_calls=not (
                                    body.get("previous_response_id") or body.get("conversation")
                                ),
                                history=json.loads(original_body_bytes),
                            )
                            resp_json = final_resp_json
                            # Remove encoding headers since content is now
                            # uncompressed JSON we synthesized.
                            ccr_response_headers = {
                                k: v
                                for k, v in response.headers.items()
                                if k.lower() not in ("content-encoding", "content-length")
                            }
                            response = httpx.Response(
                                status_code=200,
                                content=json.dumps(final_resp_json).encode(),
                                headers=ccr_response_headers,
                            )
                            logger.info(
                                f"[{request_id}] CCR: Retrieval handled successfully (responses)"
                            )
                        except Exception as e:
                            logger.error(
                                f"[{request_id}] CCR: Response handling failed (responses): {e}"
                            )
                            # NO SILENT FALLBACK: re-raise so the client sees a
                            # clear failure instead of an unresolved tool_call
                            # it can't act on. Matches the OpenAI backend-path
                            # block in handle_openai_chat; see
                            # feedback_no_silent_fallbacks.
                            raise

                    # Memory: handle memory tool calls in Responses API response
                    if (
                        self.memory_handler
                        and memory_user_id
                        and responses_server_memory_tool_names
                        and resp_json
                        and response.status_code == 200
                        and self.memory_handler.has_memory_tool_calls(resp_json, "openai")
                    ):
                        try:
                            # Only the calls to tools this proxy injected.
                            output_items = resp_json.get("output", [])
                            memory_fc_items = [
                                item
                                for item in output_items
                                if isinstance(item, dict)
                                and item.get("type") == "function_call"
                                and item.get("name") in responses_server_memory_tool_names
                            ]

                            # Execute memory tool calls
                            tool_outputs: list[dict[str, Any]] = []
                            for fc in memory_fc_items:
                                call_id = fc.get("call_id", fc.get("id", ""))
                                name = fc.get("name", "")
                                args_str = fc.get("arguments") or "{}"
                                try:
                                    args = json.loads(args_str)
                                except (json.JSONDecodeError, TypeError):
                                    args = {}

                                result = await self.memory_handler._execute_memory_tool(
                                    name,
                                    args,
                                    memory_user_id,
                                    "openai",
                                    request_context=memory_request_ctx,
                                )

                                tool_outputs.append(
                                    {
                                        "type": "function_call_output",
                                        "call_id": call_id,
                                        "output": result,
                                    }
                                )

                            if tool_outputs:
                                # Make a stateless continuation with the complete
                                # item history instead of relying on retained state.
                                continuation_body = {
                                    **body,
                                    "input": [
                                        *_responses_stateless_input_items(body.get("input")),
                                        *_responses_stateless_output_items(output_items),
                                        *tool_outputs,
                                    ],
                                }
                                continuation_body.pop("previous_response_id", None)

                                cont_response = await self._retry_request(
                                    "POST", url, headers, continuation_body
                                )
                                resp_json = cont_response.json()
                                response = cont_response
                                logger.info(
                                    f"[{request_id}] Memory: Handled {len(tool_outputs)} "
                                    f"tool call(s) with continuation for user {memory_user_id} (responses)"
                                )
                        except Exception as e:
                            logger.warning(
                                f"[{request_id}] Memory tool handling failed (responses): {e}"
                            )

                    # Cost is recorded once by the outcome funnel below; here we only
                    # compute the cache-write / uncached split the funnel needs.
                    # (Recording here too double-counted spend + budget on this path.)
                    # Reads include the hook's re-drives added above.
                    (
                        cache_read_tokens,
                        cache_write_tokens,
                        uncached_input_tokens,
                        cache_inferred,
                    ) = _openai_responses_cache_split(
                        total_input_tokens,
                        cache_read_tokens,
                        _hook_reported_write(_reported_cache_write(details), _resp_hook_usage),
                    )

                    # Was: optimized := provider count, then original := max(original,
                    # optimized + saved) to stop `attempted` exceeding `original`.
                    # That paper over the symptom by inflating `original` upward,
                    # which is why the beacon still shipped `eligible_pct > 100`
                    # from the other emit sites that lacked the same fudge. The
                    # real cause was mixing tokenizer scales; keep the local pair
                    # coherent and hand the provider count over separately.
                    effective_optimized_tokens = optimized_tokens
                    effective_original_tokens = original_tokens

                    _resp_log_tags = {
                        **(tags or {}),
                        "auth_mode": auth_mode.value if auth_mode else "payg",
                        "endpoint": "responses_http",
                    }

                    # OpenAI Responses HTTP (non-WS, non-streaming). Codex
                    # uses this path when configured for HTTP transport.
                    # Pre-refactor `cache_hit` was hardcoded False on
                    # RequestLog even when cache_read>0 — funnel derives
                    # it correctly.
                    from headroom.proxy.helpers import compute_turn_id

                    # A next turn naming this response keeps this arm.
                    if isinstance(resp_json, dict):
                        remember_response_arm_key(resp_json.get("id"), _output_arm_key)
                    await self._record_request_outcome(
                        RequestOutcome(
                            request_id=request_id,
                            provider="openai",
                            model=model,
                            status_code=response.status_code,
                            original_tokens=effective_original_tokens,
                            optimized_tokens=effective_optimized_tokens,
                            provider_input_tokens=total_input_tokens,
                            output_tokens=output_tokens,
                            thinking_tokens=_thinking.tokens,
                            thinking_inferred=_thinking.inferred,
                            tokens_saved=tokens_saved,
                            attempted_input_tokens=attempted_input_tokens,
                            cache_read_tokens=cache_read_tokens,
                            cache_write_tokens=cache_write_tokens,
                            uncached_input_tokens=uncached_input_tokens,
                            cache_inferred=cache_inferred,
                            total_latency_ms=total_latency,
                            overhead_ms=optimization_latency,
                            transforms_applied=tuple(transforms_applied),
                            waste_signals=waste_signals_dict,
                            num_messages=len(messages) if isinstance(messages, list) else 0,
                            tags=_resp_log_tags,
                            conversation_key=responses_conversation_key,
                            conversation_tokens_saved=tokens_saved,
                            savings_measure=savings_measure,
                            turn_id=compute_turn_id(model, body.get("instructions"), messages),
                            request_messages=messages
                            if getattr(self.config, "log_full_messages", False)
                            else None,
                            client=client,
                        )
                    )

                    logger.info(
                        f"[{request_id}] /v1/responses {safe_id(model)}: {total_input_tokens:,} tokens"
                    )

                    # Capture Codex rate-limit window data from response headers
                    from headroom.subscription.codex_rate_limits import (
                        get_codex_rate_limit_state,
                    )

                    get_codex_rate_limit_state().update_from_headers(dict(response.headers))

                    # Remove compression headers
                    response_headers = _sanitize_forwarded_response_headers(response.headers)

                    if buffered_stream_ccr and response.status_code == 200 and resp_json:
                        sse_headers = {
                            k: v
                            for k, v in response_headers.items()
                            if k.lower() not in ("content-length", "content-type")
                        }
                        if _ccr_response_handler and _ccr_response_handler.has_ccr_tool_calls(
                            resp_json, "openai_responses"
                        ):
                            # Handling above didn't fully resolve the retrieve
                            # call (e.g. max rounds hit, or it was mixed with a
                            # non-CCR tool call). Fail closed rather than stream
                            # a response the client can't act on — matches the
                            # Anthropic buffered path's residual-CCR guard.
                            logger.warning(
                                f"[{request_id}] CCR: Buffered streaming Responses "
                                "reply still contains headroom_retrieve after "
                                "handling; failing closed"
                            )

                            # Same split as the Chat twin: a plain JSON error
                            # works on both sides of the commit. The wrapper
                            # turns it into the typed stream event if SSE is
                            # already on the wire.
                            return Response(
                                content=OPENAI_RESPONSES_ERROR_FORMAT.json_body(
                                    "Unable to safely complete streamed CCR retrieval."
                                ),
                                media_type="application/json",
                                headers=sse_headers,
                                status_code=502,
                            )

                        async def _buffered_ccr_sse():
                            for event in _openai_responses_to_sse(resp_json):
                                yield event

                        return StreamingResponse(
                            _buffered_ccr_sse(),
                            media_type="text/event-stream",
                            headers=sse_headers,
                        )

                    if buffered_stream_ccr and response.status_code == 200 and not resp_json:
                        logger.warning(
                            f"[{request_id}] CCR: rejecting malformed buffered Responses 200 "
                            f"reply (content-type={response.headers.get('content-type')!r}, "
                            f"body_bytes={len(response.content)})"
                        )
                        return Response(
                            content=json.dumps(
                                {
                                    "error": {
                                        "type": "upstream_protocol_error",
                                        "message": "Upstream returned an invalid buffered response.",
                                    }
                                }
                            ),
                            status_code=502,
                            media_type="application/json",
                        )

                    # Inline marker resolution, non-streaming only. Runs
                    # outside the has_ccr_tool_calls gate above on purpose:
                    # the #2509 case has no retrieve tool call at all.
                    if (
                        getattr(self.config, "ccr_resolve_markers_inline", False)
                        and resp_json
                        and response.status_code == 200
                    ):
                        resolved_json = resolve_markers_in_response(resp_json)
                        return Response(
                            content=json.dumps(resolved_json).encode(),
                            status_code=response.status_code,
                            headers=response_headers,
                        )

                    return Response(
                        content=response.content,
                        status_code=response.status_code,
                        headers=response_headers,
                    )

            if buffered_stream_ccr:
                operation = asyncio.create_task(_buffered_ccr_operation())

                # Same wrapper as the Anthropic twin; only the error wire format
                # differs. See headroom/proxy/buffered_ccr_response.py (#3079).
                _buffered_call = buffered_ccr_asgi_call(
                    operation=operation,
                    fmt=OPENAI_RESPONSES_ERROR_FORMAT,
                    grace_seconds=getattr(
                        self.config,
                        "buffered_ccr_grace_seconds",
                        DEFAULT_BUFFERED_CCR_GRACE_SECONDS,
                    ),
                    record_failed=self.metrics.record_failed,
                    request_id=request_id,
                )

                class _BufferedCCRResponse(Response):
                    async def __call__(self, scope, receive, send):  # noqa: ANN001
                        await _buffered_call(scope, receive, send)

                return _BufferedCCRResponse(media_type="text/event-stream")
            return await _buffered_ccr_operation()
        except Exception as e:
            await self.metrics.record_failed(provider="openai")
            log_request_failure(request_id, "OpenAI responses request", e, model=model)
            if is_watchdog_timeout(e):
                return JSONResponse(
                    status_code=504,
                    content=public_errors.openai_error_body(
                        public_errors.UPSTREAM_TIMEOUT, request_id=str(request_id)
                    ),
                )
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "message": "An error occurred while processing your request. Please try again.",
                        "type": "server_error",
                        "code": "proxy_error",
                    }
                },
            )

    def _notify_ws_upstream_observers(
        self, url: str, headers: dict[str, str], payload: str
    ) -> None:
        """Tell each registered observer about a frame just sent upstream on a
        Responses WebSocket: its URL, the upstream headers (credentials
        included) and the frame as sent, after compression. This is the only
        place an extension can see what a WebSocket turn sent upstream; HTTP
        turns are visible on ``http_client``. Observers are plain callables in
        ``self.ws_upstream_observers`` and must return at once."""
        for observer in getattr(self, "ws_upstream_observers", ()):
            try:
                observer(url, headers, payload)
            except Exception:  # noqa: BLE001 - an extension must not break the user's turn
                logger.warning(
                    "WS upstream observer %s failed",
                    getattr(observer, "__qualname__", type(observer).__name__),
                    exc_info=True,
                )

    async def handle_openai_responses_ws(self, websocket: WebSocket) -> None:
        """WebSocket proxy for /v1/responses (Codex gpt-5.4+).

        Newer Codex versions use WebSocket instead of HTTP POST for the
        Responses API.  This handler:
        1. Validates origin and routing, then accepts ChatGPT-auth sessions
           immediately or API-key sessions after the upstream handshake
        2. Receives the first message (``response.create`` request)
        3. Opens an upstream WebSocket to OpenAI
        4. Compresses eligible `response.create` text through the Python
           ContentRouter path, then sends the request upstream
        5. Relays all subsequent messages bidirectionally
        """
        try:
            import websockets
        except ImportError:
            await websocket.accept()
            await websocket.close(
                code=1011,
                reason="websockets package not installed. pip install websockets",
            )
            return

        request_id = await self._next_request_id()
        session_id = uuid.uuid4().hex

        # Stage-timer — captures per-stage durations for the structured
        # log emitted on session close. Unit 2 instrumentation.
        stage_timer = StageTimer()
        session_started_at = time.perf_counter()

        # Unit 3: initialize registry variables *before* accept so the
        # outermost ``finally`` can rely on them existing even if
        # registration itself fails for some reason.
        ws_sessions: WebSocketSessionRegistry | None = getattr(self, "ws_sessions", None)
        session_handle: WSSessionHandle | None = None
        termination_cause: TerminationCause = "unknown"
        client_close_code: int | None = None
        upstream_close_code: int | None = None

        # Forward client headers to upstream, adding required OpenAI-Beta header
        ws_headers = dict(websocket.headers)
        _ws_url_obj = getattr(websocket, "url", None)
        _ws_url = str(_ws_url_obj) if _ws_url_obj is not None else ""
        _ws_path = getattr(_ws_url_obj, "path", "") if _ws_url_obj is not None else ""
        if not _ws_path:
            _ws_path = "/v1/responses"
        if not _is_allowed_websocket_origin(
            ws_headers, request_scheme=effective_request_scheme(websocket)
        ):
            logger.warning(
                "event=websocket_origin_not_allowed request_id=%s session_id=%s path=%s origin=%r",
                request_id,
                session_id,
                _ws_path,
                _header_get(ws_headers, "origin"),
            )
            await websocket.close(code=1008, reason="origin not allowed")
            return

        client_info = getattr(websocket, "client", None)
        client_host = getattr(client_info, "host", None)
        if client_host:
            bind_upstream_client(upstream_client_key(str(client_host)))

        # ChatGPT session auth always routes to chatgpt.com, so an override it
        # would never use must not be able to reject the handshake.
        override_headers = {} if _resolve_codex_routing_headers(ws_headers)[1] else ws_headers
        raw_upstream_override = _header_get(override_headers, _OPENAI_BASE_URL_HEADER)
        has_upstream_override = raw_upstream_override is not None
        try:
            from fastapi import HTTPException

            custom_upstream_base_url = await _resolve_openai_upstream_base_async(override_headers)
        except ValueError:
            logger.warning(
                "event=websocket_invalid_base_url request_id=%s session_id=%s path=%s",
                request_id,
                session_id,
                _ws_path,
            )
            await websocket.close(code=1008, reason="invalid upstream base URL")
            return
        except HTTPException:
            logger.warning(
                "event=websocket_unsafe_base_url request_id=%s session_id=%s path=%s",
                request_id,
                session_id,
                _ws_path,
            )
            await websocket.close(code=1008, reason="unsafe upstream base URL")
            return
        if has_upstream_override and custom_upstream_base_url is None:
            logger.warning(
                "event=websocket_invalid_base_url request_id=%s session_id=%s path=%s",
                request_id,
                session_id,
                _ws_path,
            )
            await websocket.close(code=1008, reason="invalid upstream base URL")
            return

        # Budget check
        cost_tracker = self.cost_tracker
        if cost_tracker:
            allowed, _ = cost_tracker.check_budget()
            if not allowed:
                logger.warning(
                    "event=websocket_budget_exceeded request_id=%s session_id=%s",
                    request_id,
                    session_id,
                )
                await websocket.close(
                    code=1008,
                    reason=cost_tracker.budget_denial_detail()[:120],
                )
                return
        # WS sessions bypass the HTTP middleware that stamps X-Client: codex on
        # the Responses endpoint, so apply the same path-based stamp here before
        # classify_client runs (parallels server.py / should_stamp_codex_client).
        codex_client_was_stamped = should_stamp_codex_client(_ws_path, ws_headers)
        raw_client = classify_client(ws_headers)
        if codex_client_was_stamped:
            ws_headers["x-client"] = "codex"
        # Identify the WS harness before downstream auth/header rewrites.
        # Captured in closure so per-turn RequestOutcome can stamp it.
        client = classify_client(ws_headers)
        codex_identified = is_identified_codex_client(ws_headers, stamped=codex_client_was_stamped)
        # WS sessions bypass the HTTP middleware, so bind the project here;
        # per-turn outcome emission inside this task inherits the context. An
        # explicit X-Headroom-Project header wins; otherwise fall back to the
        # /p/<name> path prefix already bound by WebSocketProjectPrefixMiddleware
        # so prefix-only clients (aider, Copilot BYOK, Cursor) stay attributed.
        set_current_project(classify_project(ws_headers) or get_current_project())
        metrics_for_inbound_ws = getattr(self, "metrics", None)
        if metrics_for_inbound_ws is not None and hasattr(
            metrics_for_inbound_ws, "record_inbound_request"
        ):
            with contextlib.suppress(Exception):
                metrics_for_inbound_ws.record_inbound_request(method="WS", path=_ws_path)
        logger.info(
            "event=proxy_inbound_websocket request_id=%s session_id=%s path=%s "
            "client=%s header_count=%d",
            request_id,
            session_id,
            _ws_path,
            getattr(websocket, "client", ""),
            len(ws_headers),
        )
        from headroom.proxy.helpers import capture_codex_wire_debug

        capture_codex_wire_debug(
            "ws_inbound_handshake",
            request_id=request_id,
            session_id=session_id,
            transport="websocket",
            direction="client_to_headroom",
            url=_ws_url,
            headers=ws_headers,
            metadata={"path": _ws_path},
        )
        # Extract per-request tags from headers up front so the
        # session-end RequestLog can attach them. `_extract_tags` is
        # the same helper the HTTP handlers use; on a WebSocket the
        # tags come from `x-headroom-tag-*` headers in the upgrade
        # handshake. Returns `{}` when no tags are present.
        _extract_ws_tags = getattr(self, "_extract_tags", None)
        ws_tags = _extract_ws_tags(ws_headers) if callable(_extract_ws_tags) else {}
        # Savings attribution rows (turn hooks, tool-search deferral) of the frame
        # being rewritten, until ``_ws_frame`` moves them onto its ``_WsFrame``
        # to book with that frame's response. Each frame compresses into its
        # own dict: a timed-out compression thread keeps running and must not
        # book rows for a frame sent uncompressed. Coalesced per source by
        # ``accumulate_savings``, so it stays small.
        ws_turn_savings: list[dict[str, Any]] = []
        # The same frame's tool-schema savings tags (TOOL_SCHEMA_SAVINGS_TAGS),
        # summed. Additive to ``tokens_saved``; they travel the same way.
        ws_turn_tool_tags: dict[str, int] = {}

        # Extract subprotocol from client — this is an application-level negotiation
        # that MUST be forwarded end-to-end (unlike sec-websocket-key which is per-connection).
        # Codex and OpenAI negotiate a subprotocol; stripping it causes OpenAI to return 500.
        client_subprotocols: list[str] = []
        raw_protocol = ws_headers.get("sec-websocket-protocol", "")
        if raw_protocol:
            client_subprotocols = [p.strip() for p in raw_protocol.split(",") if p.strip()]

        # Forward all client headers except hop-by-hop / per-connection headers.
        # These are WebSocket handshake mechanics that the `websockets` library
        # generates fresh for the upstream connection — forwarding them would conflict.
        # Everything else (auth, org, beta, user-agent, custom headers) is forwarded as-is.
        _skip_headers = WS_HOP_BY_HOP_HEADERS
        # PR-A5 (P5-49): also drop internal x-headroom-* from the upstream
        # WebSocket handshake. Inbound reads on `ws_headers` (memory user-id
        # below) keep working because we filter only when building
        # `upstream_headers`, not when reading from `ws_headers`.
        from headroom.proxy.helpers import (
            _strip_internal_headers as _strip_internal,
        )
        from headroom.proxy.helpers import (
            log_outbound_headers as _log_outbound_headers,
        )

        _ws_pre_strip_filtered: dict[str, str] = {}
        for k, v in ws_headers.items():
            if k.lower() not in _skip_headers:
                _ws_pre_strip_filtered[k] = v
        _ws_pre_strip_count = sum(
            1 for k in _ws_pre_strip_filtered if k.lower().startswith("x-headroom-")
        )
        upstream_headers = _strip_internal(_ws_pre_strip_filtered)
        _log_outbound_headers(
            forwarder="openai_responses_ws",
            stripped_count=_ws_pre_strip_count,
            request_id=request_id,
        )

        upstream_headers, is_chatgpt_auth = _resolve_codex_routing_headers(upstream_headers)
        memory_client = (
            "codex" if is_chatgpt_auth else (None if codex_client_was_stamped else raw_client)
        )
        # OpenAI rejects newer Codex models when this client-only lite header leaks upstream.
        upstream_headers = {
            key: value
            for key, value in upstream_headers.items()
            if key.lower()
            not in {
                _CODEX_RESPONSES_LITE_HEADER,
                "x-codex-turn-metadata",
            }
        }
        ws_memory_tools_allowed = _allow_responses_memory_tools(is_chatgpt_auth)
        _lower_headers = {k.lower(): v for k, v in upstream_headers.items()}

        # Build upstream WebSocket URL based on auth mode
        if is_chatgpt_auth:
            # ChatGPT session auth → route to chatgpt.com backend
            upstream_url = codex_responses_websocket_url()
            logger.debug(
                f"[{request_id}] WS: ChatGPT session auth detected, routing to chatgpt.com"
            )
        else:
            # API key auth → route to the OpenAI API, a client-selected
            # compatible upstream (x-headroom-base-url), or a configured gateway.
            if custom_upstream_base_url is not None:
                base = custom_upstream_base_url
                handler_path = _resolve_openai_handler_path(
                    ws_headers, handler_path=_OPENAI_RESPONSES_PATH
                )
            else:
                base = self.OPENAI_API_URL
                handler_path = "/v1/responses"
            ws_base = re.sub(r"^http(s?)://", r"ws\1://", base)
            upstream_url = build_copilot_upstream_url(ws_base, handler_path)
            ws_query = getattr(_ws_url_obj, "query", "") if _ws_url_obj is not None else ""
            if ws_query and custom_upstream_base_url is not None:
                upstream_url = _append_request_query(upstream_url, ws_query)

        ws_connect: Any = websockets.connect
        ws_pin = None
        ws_pinned_addresses: tuple[str, ...] = ()
        if custom_upstream_base_url is not None and not is_chatgpt_auth:
            no_redirect_connect = _websocket_no_redirect_connect(websockets)
            if no_redirect_connect is None:
                logger.warning(
                    "event=websocket_redirect_protection_unavailable request_id=%s session_id=%s",
                    request_id,
                    session_id,
                )
                await websocket.close(
                    code=1008,
                    reason="cannot enforce websocket redirect policy",
                )
                return
            ws_connect = no_redirect_connect
            ws_hostname = urlparse(upstream_url).hostname or ""
            ws_pin = guarded_pin(ws_hostname)
            if ws_pin is not None:
                proxy_url = _websocket_proxy_for_url(upstream_url)
                if proxy_url is not None:
                    if not proxied_destination_listed(custom_upstream_base_url):
                        logger.warning(
                            "event=websocket_proxied_custom_upstream_refused "
                            "request_id=%s session_id=%s",
                            request_id,
                            session_id,
                        )
                        await websocket.close(code=1008, reason="cannot pin proxied upstream")
                        return
                elif ws_pin.addresses:
                    ws_pinned_addresses = _interleave_websocket_addresses(ws_pin.addresses)

        # Resolve Copilot auth for this upstream FIRST, before any generic
        # OpenAI-key fallback below -- ensures a real client-supplied Copilot
        # credential is used/preserved, and Headroom's own credential fetch
        # only kicks in when the client truly sent none.
        upstream_headers = await apply_copilot_api_auth(upstream_headers, url=upstream_url)

        capture_codex_wire_debug(
            "ws_upstream_handshake",
            request_id=request_id,
            session_id=session_id,
            transport="websocket",
            direction="headroom_to_upstream",
            url=upstream_url,
            headers=upstream_headers,
            metadata={
                "is_chatgpt_auth": is_chatgpt_auth,
                "subprotocols": client_subprotocols,
            },
        )

        logger.info(
            "[%s] WS /v1/responses accepted (route=%s, auth_mode=%s, subprotocols=%s)",
            request_id,
            "chatgpt_subscription" if is_chatgpt_auth else "openai_api",
            classify_auth_mode(ws_headers).value,
            client_subprotocols,
        )

        # Ensure Authorization header is present — fall back to OPENAI_API_KEY env var.
        # Safety net for clients that don't forward auth headers via WebSocket upgrade.
        # Resolved AFTER apply_copilot_api_auth (moved earlier, see below) so a
        # real client-supplied Copilot credential is never mistaken for, or
        # clobbered by, this unrelated OpenAI-key fallback.
        if not any(k.lower() == "authorization" for k in upstream_headers):
            if custom_upstream_base_url is None:
                api_key = os.environ.get("OPENAI_API_KEY")
                if api_key:
                    upstream_headers["Authorization"] = f"Bearer {api_key}"
                    logger.debug(
                        f"[{request_id}] WS: injected Authorization from OPENAI_API_KEY env"
                    )
                else:
                    logger.warning(
                        f"[{request_id}] WS: no Authorization header from client and "
                        f"OPENAI_API_KEY not set — upstream will likely reject"
                    )
            else:
                # Same scoping as the HTTP path: the env key only reaches a
                # trusted OpenAI origin, never a client-selected host.
                upstream_headers = apply_openai_api_key_fallback(
                    upstream_headers,
                    upstream_url=custom_upstream_base_url,
                    config=self.config,
                    request_id=request_id,
                )

        # Ensure the required beta header is present — OpenAI returns 500 without it.
        # PR-A6 (P5-50): use the deterministic `merge_openai_beta` helper
        # so the auto-injected `responses_websockets=2026-02-06` is
        # appended to the client's value (preserving order, deduping
        # case-insensitively) rather than overwriting it. The
        # SessionBetaTracker also records the merge so a future cross-
        # connection sticky model can replay tokens by session_id.
        from headroom.proxy.helpers import (
            get_session_beta_tracker as _get_session_beta_tracker_ws,
        )
        from headroom.proxy.helpers import (
            log_beta_header_merge as _log_beta_header_merge_ws,
        )
        from headroom.proxy.helpers import merge_openai_beta as _merge_openai_beta_ws

        _ws_required_tokens = ["responses_websockets=2026-02-06"]
        # Read the original (pre-merge) client value from the WS headers
        # to preserve casing and ordering.
        _ws_client_beta_value: str | None = None
        for _k, _v in upstream_headers.items():
            if _k.lower() == "openai-beta":
                _ws_client_beta_value = _v
                break
        # Record session-stickiness BEFORE adding required tokens so the
        # tracker stores the canonical client baseline.
        _ws_sticky_beta = _get_session_beta_tracker_ws().record_and_get_sticky_betas(
            provider="openai",
            session_id=session_id,
            client_value=_ws_client_beta_value,
        )
        _ws_merged_beta = _merge_openai_beta_ws(_ws_sticky_beta, _ws_required_tokens)
        # Replace any existing case-variants of openai-beta with the
        # canonical "OpenAI-Beta" key carrying the merged value.
        _ws_existing_keys = [_k for _k in upstream_headers if _k.lower() == "openai-beta"]
        for _k in _ws_existing_keys:
            del upstream_headers[_k]
        if _ws_merged_beta:
            upstream_headers["OpenAI-Beta"] = _ws_merged_beta
        _ws_client_beta_count = (
            len([t for t in (_ws_client_beta_value or "").split(",") if t.strip()])
            if _ws_client_beta_value
            else 0
        )
        _ws_merged_beta_count = (
            len([t for t in _ws_merged_beta.split(",") if t.strip()]) if _ws_merged_beta else 0
        )
        _log_beta_header_merge_ws(
            provider="openai",
            session_id=session_id,
            client_betas_count=_ws_client_beta_count,
            sticky_betas_count=_ws_merged_beta_count,
            headroom_added=_ws_required_tokens,
            request_id=request_id,
        )

        capture_codex_wire_debug(
            "ws_upstream_handshake_final",
            request_id=request_id,
            session_id=session_id,
            transport="websocket",
            direction="headroom_to_upstream",
            url=upstream_url,
            headers=upstream_headers,
            metadata={
                "is_chatgpt_auth": is_chatgpt_auth,
                "subprotocols": client_subprotocols,
            },
        )

        logger.debug(
            f"[{request_id}] WS upstream headers: "
            f"{[k for k in upstream_headers if k.lower() != 'authorization']}, "
            f"subprotocols={client_subprotocols}"
        )
        accept_subprotocol = client_subprotocols[0] if client_subprotocols else None
        accepted_client_ws = False
        ws_race_cleanup_tasks: list[asyncio.Task[Any]] = []

        def _register_accepted_session() -> None:
            nonlocal session_handle
            if session_handle is not None or ws_sessions is None:
                return
            client_addr: str | None = None
            client_info = getattr(websocket, "client", None)
            if client_info is not None:
                host = getattr(client_info, "host", None)
                port = getattr(client_info, "port", None)
                if host is not None and port is not None:
                    client_addr = f"{host}:{port}"
                elif host is not None:
                    client_addr = str(host)
            session_handle = WSSessionHandle(
                session_id=session_id,
                request_id=request_id,
                client_addr=client_addr,
                upstream_url=upstream_url,
            )
            ws_sessions.register(session_handle)
            metrics = getattr(self, "metrics", None)
            if metrics is not None and hasattr(metrics, "inc_active_ws_sessions"):
                try:
                    metrics.inc_active_ws_sessions()
                except Exception:  # pragma: no cover - defensive
                    pass

        def _schedule_usage_poll() -> None:
            with contextlib.suppress(Exception):
                from headroom.subscription.codex_rate_limits import (
                    maybe_schedule_usage_poll,
                )
                from headroom.subscription.credential_policy import (
                    is_local_operator_connection,
                )

                # The poll spends the caller's own bearer: local operator only
                # (01-F16).
                maybe_schedule_usage_poll(
                    ws_headers,
                    from_local_operator=is_local_operator_connection(websocket),
                )

        try:
            # ChatGPT-auth sessions no longer need upstream x-codex-* headers on
            # the client-facing 101, so accept them before the upstream retry
            # loop. API-key sessions still connect first so the allowlisted
            # handshake headers remain attachable there.
            if is_chatgpt_auth:
                async with stage_timer.measure("accept"):
                    await websocket.accept(subprotocol=accept_subprotocol)
                accepted_client_ws = True
                _register_accepted_session()
                _schedule_usage_poll()

            # --- Connect to upstream OpenAI WebSocket ---
            logger.info(f"[{request_id}] WS /v1/responses connecting to {upstream_url}")

            # Same trust policy as the HTTP upstream client: the OS trust store
            # (Windows machine store, macOS Keychain) plus any configured
            # corporate bundle. Plain certifi misses both, causing HTTP 500 on
            # wss:// connections behind TLS inspection.
            from headroom.proxy.ssl_context import build_websocket_ssl

            use_ssl: ssl.SSLContext | bool | None = (
                build_websocket_ssl() if upstream_url.startswith("wss://") else None
            )

            ws_connected = False
            ws_connect_attempts = max(1, getattr(self.config, "retry_max_attempts", 3))
            if ws_pinned_addresses:
                ws_connect_attempts = max(ws_connect_attempts, len(ws_pinned_addresses))
            ws_base_open_timeout = max(30, self.config.connect_timeout_seconds * 3)
            ws_last_err: Exception | None = None
            _upstream_connect_started = time.perf_counter()
            _upstream_connect_recorded = False
            _upstream_first_event_started: float | None = None
            upstream: Any = None
            from headroom.proxy.helpers import merge_extra_headers

            # The WS upstream comes from the ChatGPT backend, the request's
            # x-headroom-base-url override, or OPENAI_API_URL.
            upstream_headers = merge_extra_headers(
                upstream_headers,
                self._openai_extra_headers_for_upstream(
                    custom_upstream_base_url or self.OPENAI_API_URL
                ),
                upstream_url=custom_upstream_base_url,
                config=self.config,
                provider="openai",
            )

            ws_subprotocols = (
                [websockets.Subprotocol(p) for p in client_subprotocols]
                if client_subprotocols and hasattr(websockets, "Subprotocol")
                else client_subprotocols or None
            )

            async def _dial_ws(address: str | None, open_timeout: float) -> Any:
                attempt_kwargs: dict[str, Any] = {"host": address} if address is not None else {}
                # Before websockets 16 the client appends its own User-Agent
                # next to the forwarded one.
                if any(name.lower() == "user-agent" for name in upstream_headers):
                    attempt_kwargs["user_agent_header"] = None
                return await ws_connect(
                    upstream_url,
                    additional_headers=upstream_headers,
                    subprotocols=ws_subprotocols,
                    ssl=use_ssl,
                    open_timeout=open_timeout,
                    close_timeout=10,
                    ping_interval=20,
                    # Image-generation turns go silent for 20-60s while the
                    # model renders (a single ``image_generation_call`` event,
                    # then a long quiet gap with no data frames). A 20s pong
                    # deadline false-kills the still-healthy upstream
                    # mid-render with ``upstream_error`` before the image
                    # lands. Keep ``ping_interval`` for NAT keepalive but do
                    # not tear the session down on a missing pong.
                    ping_timeout=None,
                    # The finished image arrives inline as a single base64
                    # frame that exceeds the websockets default 1 MiB cap,
                    # raising ``PayloadTooBig`` exactly as the image lands.
                    # The relay must accept frames as large as the endpoints
                    # do, so do not cap the upstream payload size.
                    max_size=None,
                    **attempt_kwargs,
                )

            if ws_pinned_addresses and ws_pin is not None:
                race_started = time.monotonic()
                remaining_pin_at_start = ws_pin.expires_at - race_started
                if remaining_pin_at_start <= 0:
                    logger.warning(
                        "event=websocket_upstream_pin_expired request_id=%s session_id=%s",
                        request_id,
                        session_id,
                    )
                    await websocket.close(code=1008, reason="upstream pin expired")
                    return
                race_deadline = race_started + remaining_pin_at_start * (
                    _WEBSOCKET_PIN_RACE_FRACTION
                )
                pending_attempts = [
                    ws_pinned_addresses[i % len(ws_pinned_addresses)]
                    for i in range(ws_connect_attempts)
                ]
                active: dict[asyncio.Task[Any], str] = {}
                stagger_task: asyncio.Task[Any] | None = None
                loser_connections: list[Any] = []
                pin_expired = False
                failures: Counter[str] = Counter()

                async def _dial_pinned(address: str, serial_attempts_left: int) -> Any:
                    if failures[address]:
                        # Back off before redialing an address that just failed
                        # (429/401 upgrades), leaving the race time to dial.
                        backoff = jitter_delay_ms(
                            self.config.retry_base_delay_ms,
                            self.config.retry_max_delay_ms,
                            failures[address] - 1,
                        )
                        share = (race_deadline - time.monotonic()) / (2 * serial_attempts_left)
                        await asyncio.sleep(max(0.0, min(backoff / 1000, share)))
                    now = time.monotonic()
                    remaining_pin = ws_pin.expires_at - now
                    if remaining_pin <= 0:
                        raise _WebSocketPinExpired()
                    remaining_race = race_deadline - now
                    if remaining_race <= 0:
                        raise _WebSocketRaceBudgetExhausted()
                    return await _dial_ws(
                        address,
                        min(
                            ws_base_open_timeout,
                            remaining_pin,
                            remaining_race / max(1, serial_attempts_left),
                        ),
                    )

                def _launch_next_pinned() -> bool:
                    if time.monotonic() >= race_deadline:
                        return False
                    active_addresses = set(active.values())
                    for _ in range(len(pending_attempts)):
                        address = pending_attempts.pop(0)
                        if address in active_addresses:
                            pending_attempts.append(address)
                            continue
                        # Only retries for the same address run serially; overlapping
                        # dials to distinct addresses share the race budget in parallel.
                        serial_attempts_left = 1 + pending_attempts.count(address)
                        active[asyncio.create_task(_dial_pinned(address, serial_attempts_left))] = (
                            address
                        )
                        return True
                    return False

                async def _cleanup_race_losers(
                    timer_task: asyncio.Task[Any] | None,
                    tasks: set[asyncio.Task[Any]],
                    connections: list[Any],
                ) -> None:
                    if timer_task is not None:
                        if not timer_task.done():
                            timer_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await timer_task
                    if tasks:
                        for task in tasks:
                            if not task.done():
                                task.cancel()
                        results = await asyncio.gather(*tasks, return_exceptions=True)
                        for result in results:
                            if result is not None and not isinstance(result, BaseException):
                                with contextlib.suppress(Exception):
                                    await result.close()
                    for connection in connections:
                        with contextlib.suppress(Exception):
                            await connection.close()

                if _launch_next_pinned():
                    stagger_task = asyncio.create_task(
                        asyncio.sleep(_WEBSOCKET_PINNED_STAGGER_SECONDS)
                    )
                try:
                    while active:
                        wait_set: set[asyncio.Task[Any]] = set(active)
                        if stagger_task is not None:
                            wait_set.add(stagger_task)
                        done, _ = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)
                        stagger_elapsed = stagger_task is not None and stagger_task in done
                        if stagger_elapsed:
                            stagger_task = None
                        dial_done = [task for task in done if task in active]
                        failed_any = False
                        for task in dial_done:
                            address = active.pop(task)
                            if task.cancelled():
                                continue
                            exc = task.exception()
                            if exc is not None:
                                failed_any = True
                                failures[address] += 1
                                if isinstance(exc, _WebSocketPinExpired):
                                    pin_expired = True
                                else:
                                    ws_last_err = exc
                                continue
                            result = task.result()
                            if upstream is None:
                                upstream = result
                                ws_connected = True
                            else:
                                loser_connections.append(result)
                        if ws_connected:
                            cleanup_timer = stagger_task
                            if cleanup_timer is not None:
                                cleanup_timer.cancel()
                            cleanup_tasks = set(active)
                            ws_race_cleanup_tasks.append(
                                asyncio.create_task(
                                    _cleanup_race_losers(
                                        cleanup_timer,
                                        cleanup_tasks,
                                        list(loser_connections),
                                    )
                                )
                            )
                            active.clear()
                            stagger_task = None
                            loser_connections.clear()
                            break
                        if pin_expired:
                            logger.warning(
                                "event=websocket_upstream_pin_expired request_id=%s session_id=%s",
                                request_id,
                                session_id,
                            )
                            await websocket.close(code=1008, reason="upstream pin expired")
                            return
                        if stagger_elapsed or failed_any:
                            if stagger_task is not None:
                                stagger_task.cancel()
                                with contextlib.suppress(asyncio.CancelledError):
                                    await stagger_task
                                stagger_task = None
                            if _launch_next_pinned():
                                stagger_task = asyncio.create_task(
                                    asyncio.sleep(_WEBSOCKET_PINNED_STAGGER_SECONDS)
                                )
                    if ws_connected:
                        stage_timer.record(
                            "upstream_connect",
                            (time.perf_counter() - _upstream_connect_started) * 1000.0,
                        )
                        _upstream_connect_recorded = True
                        _upstream_first_event_started = time.perf_counter()
                    elif ws_pin.is_expired():
                        logger.warning(
                            "event=websocket_upstream_pin_expired request_id=%s session_id=%s",
                            request_id,
                            session_id,
                        )
                        await websocket.close(code=1008, reason="upstream pin expired")
                        return
                finally:
                    leftover_timer = stagger_task
                    leftover_tasks = set(active)
                    leftover_connections = list(loser_connections)
                    stagger_task = None
                    active.clear()
                    loser_connections.clear()
                    if leftover_timer is not None or leftover_tasks or leftover_connections:
                        await _cleanup_race_losers(
                            leftover_timer,
                            leftover_tasks,
                            leftover_connections,
                        )
            else:
                for ws_attempt in range(ws_connect_attempts):
                    attempt_open_timeout = ws_base_open_timeout
                    if ws_pin is not None and ws_pin.is_expired():
                        logger.warning(
                            "event=websocket_upstream_pin_expired request_id=%s session_id=%s",
                            request_id,
                            session_id,
                        )
                        await websocket.close(code=1008, reason="upstream pin expired")
                        return
                    try:
                        upstream = await _dial_ws(None, attempt_open_timeout)
                        ws_connected = True
                        if not _upstream_connect_recorded:
                            stage_timer.record(
                                "upstream_connect",
                                (time.perf_counter() - _upstream_connect_started) * 1000.0,
                            )
                            _upstream_connect_recorded = True
                            _upstream_first_event_started = time.perf_counter()
                        break
                    except Exception as ws_err:
                        ws_last_err = ws_err
                        if ws_attempt >= ws_connect_attempts - 1:
                            break
                        delay_with_jitter = jitter_delay_ms(
                            self.config.retry_base_delay_ms,
                            self.config.retry_max_delay_ms,
                            ws_attempt,
                        )
                        retry_delay_seconds = delay_with_jitter / 1000
                        if ws_pin is not None:
                            remaining_pin = ws_pin.expires_at - time.monotonic()
                            attempts_left = ws_connect_attempts - ws_attempt - 1
                            if attempts_left > 0 and remaining_pin > 0:
                                retry_delay_seconds = min(
                                    retry_delay_seconds,
                                    remaining_pin / (2 * attempts_left + 1),
                                )
                        logger.warning(
                            f"[{request_id}] WS upstream connect failed "
                            f"(attempt {ws_attempt + 1}/{ws_connect_attempts}): {ws_err}; "
                            f"retrying in {retry_delay_seconds * 1000:.0f}ms"
                        )
                        await asyncio.sleep(retry_delay_seconds)

            # Preserve any upstream x-codex-* handshake headers for internal
            # rate-limit state, and forward them onto the client-facing 101 only
            # for API-key sessions that have not been accepted yet.
            accept_headers: list[tuple[bytes, bytes]] = []
            if ws_connected:
                _codex_handshake = _extract_codex_handshake_headers(upstream)
                if _codex_handshake:
                    accept_headers = [
                        (name.encode("latin-1"), value.encode("latin-1"))
                        for name, value in _codex_handshake
                    ]
                    # Parity with the HTTP path: also refresh Python /stats state.
                    from headroom.subscription.codex_rate_limits import (
                        get_codex_rate_limit_state,
                    )

                    with contextlib.suppress(Exception):
                        get_codex_rate_limit_state().update_from_headers(dict(_codex_handshake))

            if not accepted_client_ws:
                _schedule_usage_poll()
                async with stage_timer.measure("accept"):
                    await websocket.accept(
                        subprotocol=accept_subprotocol,
                        headers=accept_headers or None,
                    )
                accepted_client_ws = True
                _register_accepted_session()
            # Receive the first message from client (the response.create request).
            # Bound the wait with WS_FIRST_FRAME_TIMEOUT_SECONDS so a zombie
            # client that opens the WS but never sends a frame cannot hold a
            # session slot indefinitely. The StageTimer measurement still
            # captures the elapsed time up to the timeout so operators can
            # see the slow-client pattern in the stage-timings log.
            try:
                async with stage_timer.measure("first_client_frame"):
                    first_msg_raw = await asyncio.wait_for(
                        websocket.receive_text(),
                        timeout=WS_FIRST_FRAME_TIMEOUT_SECONDS,
                    )
            except asyncio.TimeoutError:
                logger.info(
                    f"[{request_id}] WS first-frame timeout after "
                    f"{WS_FIRST_FRAME_TIMEOUT_SECONDS:.0f}s; closing session "
                    f"{session_id} (no client data)"
                )
                termination_cause = "client_timeout"
                with contextlib.suppress(Exception):
                    # 1001 (going away): server is cleanly terminating a slow
                    # client, not an internal error.
                    await websocket.close(code=1001, reason="first-frame timeout")
                # Exit the outer try so the session-lifecycle ``finally`` runs
                # deregister / metrics / stage-timings emission as usual.
                return

            # The standalone Rust proxy has a native Responses path, but the
            # CLI runtime runs this Python proxy. Compress eligible
            # `response.create` frames through the shared Python
            # CompressionUnit + ContentRouter path before upstream send.
            # Subsequent client→upstream frames are now ALSO compressed
            # via `_maybe_compress_response_create_frame` in
            # `_client_to_upstream` so long-lived subscription Codex
            # sessions get savings on every turn, not just the first.

            def _log_ws_passthrough(
                reason: str,
                *,
                frame_index: int,
                raw_bytes: int,
                frame_type: str = "",
                model: str = "",
            ) -> None:
                logger.info(
                    "[%s] WS /v1/responses frame passthrough "
                    "reason=%s frame=%d bytes=%d type=%s auth_mode=%s model=%s",
                    request_id,
                    reason,
                    frame_index,
                    raw_bytes,
                    frame_type or "unknown",
                    classify_auth_mode(ws_headers).value,
                    safe_id(model or "unknown"),
                )

            # Resolved before the frame helpers below, which read it.
            _ws_bypass = self._headroom_bypass_enabled(ws_headers)
            if _ws_bypass:
                logger.info(
                    "[%s] WS /v1/responses passthrough reason=bypass_header mutation=disabled",
                    request_id,
                )

            def _normalize_ws_response_create_for_upstream(raw_msg: str) -> str:
                """Optionally flatten Codex WS response.create frames for gateways.

                Codex sends {"type":"response.create","response":{...}}. Some
                OpenAI-compatible gateways accept the WebSocket upgrade but expect
                model/input/tools at the top level of response.create frames.
                Preserve default upstream behavior unless explicitly enabled.

                Every response.create frame headed upstream (first frame, which
                the HTTP fallback also replays, later frames, memory
                continuations) passes through here, so it also drops
                web_search_call history the frame declares no tool for (see
                ``_drop_undeclared_web_search_calls``), except on a bypass
                session, whose frames stay as the client sent them.
                """
                if not _ws_bypass:
                    raw_msg = _drop_undeclared_web_search_calls_from_frame(
                        raw_msg, request_id=request_id
                    )
                if os.environ.get(
                    "HEADROOM_OPENAI_WS_FLATTEN_RESPONSE_CREATE", ""
                ).strip().lower() not in (
                    "1",
                    "true",
                    "yes",
                    "on",
                ):
                    return raw_msg
                try:
                    parsed = json.loads(raw_msg)
                except (json.JSONDecodeError, TypeError):
                    return raw_msg
                if not isinstance(parsed, dict) or parsed.get("type") != "response.create":
                    return raw_msg
                inner = parsed.get("response")
                if not isinstance(inner, dict):
                    return raw_msg

                flattened = dict(inner)
                flattened["type"] = "response.create"
                for key, value in parsed.items():
                    if key not in {"type", "response"} and key not in flattened:
                        flattened[key] = value
                return json.dumps(flattened, ensure_ascii=False)

            body: dict[str, Any] = {}
            current_response_input: list[dict[str, Any]] = []
            current_response_template: dict[str, Any] = {}
            # Codex sends only tool outputs on previous_response_id continuations.
            # Retain resolved retrieval identities, never tool arguments or results,
            # for this connection (including rejected/repeated continuations).
            ws_tool_names_by_call_id: dict[str, str] = {}
            ws_tool_context_exhausted = False

            def _remember_ws_tool_call(item: Any) -> None:
                nonlocal ws_tool_context_exhausted
                if ws_tool_context_exhausted or not isinstance(item, dict):
                    return
                from headroom.config import is_tool_excluded, unwrap_tool_call_name

                files = getattr(self, "file_retrieval", None)
                if files is not None and files.fetched_call_ids([item]):
                    # A fetched original: exempt the same way. Includes
                    # local_shell_call, which carries no tool name.
                    call_id, name = item.get("call_id"), "headroom_retrieve"
                else:
                    if item.get("type") not in {"function_call", "custom_tool_call"}:
                        return
                    call_id = item.get("call_id")
                    name = item.get("name")
                    if not isinstance(call_id, str) or not call_id or not isinstance(name, str):
                        return
                    name = unwrap_tool_call_name(name, item.get("arguments") or item.get("input"))
                    if not is_tool_excluded(name, ("headroom_retrieve",)):
                        ws_tool_names_by_call_id.pop(call_id, None)
                        return
                if (
                    call_id not in ws_tool_names_by_call_id
                    and len(ws_tool_names_by_call_id) >= _OPENAI_RESPONSES_TOOL_CONTEXT_LIMIT
                ):
                    # Evicting an unconsumed identity would silently re-compress
                    # its original. Bound metadata and fail safe for this connection.
                    ws_tool_context_exhausted = True
                    logger.warning(
                        "[%s] WS retrieval context limit reached; "
                        "preserving tool outputs without compression for this connection",
                        request_id,
                    )
                    return
                ws_tool_names_by_call_id[call_id] = name

            tokens_saved = 0
            # Session-scoped accumulator for tokens we *attempted* to
            # compress (extracted units + schema). Drives the active-
            # compression ratio surfaced to the dashboard.
            attempted_input_tokens_total = 0
            transforms_applied: list[str] = []
            ws_frames_compressed = 0
            # ``tokens_saved`` below SUMS each frame's figure, and each frame's
            # figure is the whole transcript's removals as of that turn. The
            # conversation's running total is therefore the LAST frame's
            # figure, not the sum -- that is what the funnel differences to
            # count a removed token once (see ``conversation_savings``). A
            # turn's record carries the last frame whose response has ended
            # (``_WsTurnMeasures``); the session-end residual, the last frame's.

            ws_conversation_key: str | None = None
            ws_conversation_tokens_saved: int | None = None
            # A reconnect re-sends the transcript on a new socket: the session
            # header names the conversation across sockets, as on HTTP.
            ws_savings_identity = _responses_session_header(ws_headers) or f"ws:{session_id}"
            # The running-total pair of the frame being rewritten, when
            # compression rewrote it; ``_ws_frame`` moves it onto that frame.
            ws_frame_conversation: tuple[str | None, int] | None = None
            # Each response.create sent upstream with its savings, paired with
            # its own response: a turn's record books the frame that completed.
            ws_measures = _WsTurnMeasures()

            def _ws_frame() -> _WsFrame:
                """The client frame about to go upstream: what compression found
                in it since the previous client frame."""
                nonlocal ws_framed_tokens_saved_total, ws_framed_attempted_input_tokens_total
                nonlocal ws_frame_conversation
                frame = _WsFrame(
                    saved=tokens_saved - ws_framed_tokens_saved_total,
                    attempted=attempted_input_tokens_total - ws_framed_attempted_input_tokens_total,
                    rows=list(ws_turn_savings),
                    tool_tags=dict(ws_turn_tool_tags),
                    conversation=ws_frame_conversation,
                )
                ws_framed_tokens_saved_total = tokens_saved
                ws_framed_attempted_input_tokens_total = attempted_input_tokens_total
                ws_frame_conversation = None
                ws_turn_savings.clear()
                ws_turn_tool_tags.clear()
                return frame

            try:
                body = json.loads(first_msg_raw)
            except json.JSONDecodeError:
                # Not JSON — pass through as-is
                pass
            first_frame_is_create = isinstance(body, dict) and (
                body.get("type") == "response.create" or ("type" not in body and "input" in body)
            )
            _ws_bypass = self._headroom_bypass_enabled(ws_headers)
            if _ws_bypass:
                logger.info(
                    "[%s] WS /v1/responses passthrough reason=bypass_header mutation=disabled",
                    request_id,
                )
            elif first_frame_is_create and await self._run_ws_create_hooks(
                body, ws_headers, session_id
            ):
                first_msg_raw = json.dumps(body)
            if isinstance(body, dict) and body:
                ws_response_body_for_store = (
                    body["response"] if isinstance(body.get("response"), dict) else body
                )
                if _ensure_chatgpt_responses_store_false(
                    ws_response_body_for_store,
                    is_chatgpt_auth=is_chatgpt_auth,
                ):
                    first_msg_raw = json.dumps(body)
                    logger.info(f"[{request_id}] WS Responses: forced store=false for ChatGPT auth")
            ws_input_tokens_total = 0
            ws_output_tokens_total = 0
            ws_cache_read_tokens_total = 0
            ws_cache_write_tokens_total = 0
            ws_uncached_input_tokens_total = 0
            # Whether the latest usage frame's write was inferred rather than
            # reported (see _openai_responses_cache_split). One flag for the
            # summed deltas: a session that mixed reported and unreported
            # frames would misprice one kind, which Codex does not do.
            ws_cache_inferred = True
            ws_recorded_input_tokens_total = 0
            ws_recorded_output_tokens_total = 0
            ws_recorded_cache_read_tokens_total = 0
            ws_recorded_cache_write_tokens_total = 0
            ws_recorded_uncached_input_tokens_total = 0
            # Compression savings already attached to a sent frame (_ws_frame).
            ws_framed_tokens_saved_total = 0
            ws_framed_attempted_input_tokens_total = 0
            ws_response_create_frames = 1
            # Per-connection traffic-learner dedup: tool-call ids already
            # observed on this WS, so a replayed transcript (each turn resends
            # the full history; reconnect replays it wholesale) is not counted
            # as new evidence. Seeded from the first frame as a baseline.
            ws_learner_seen_call_ids: set[str] = set()
            ws_client_frames_total = 1
            ws_upstream_frames_total = 0
            ws_cancel_frames = 0
            ws_last_client_frame_type = str(body.get("type") or "unknown") if body else "unknown"
            ws_last_upstream_frame_type = "unknown"
            ws_client_disconnect_seen = False
            ws_overhead_ms_total = 0.0
            ws_recorded_overhead_ms_total = 0.0
            ws_compression_timing_totals: dict[str, float] = {}
            ws_recorded_compression_timing_totals: dict[str, float] = {}
            ws_ttfb_ms: float | None = None
            ws_recorded_ttfb_ms = False

            capture_codex_wire_debug(
                "ws_inbound_first_frame",
                request_id=request_id,
                session_id=session_id,
                transport="websocket",
                direction="client_to_headroom",
                url=_ws_url,
                body=body if body else None,
                raw_text=None if body else first_msg_raw,
                metadata={"frame": 1},
            )

            def _record_ws_compression_overhead(duration_ms: float) -> None:
                nonlocal ws_overhead_ms_total
                ws_overhead_ms_total += max(0.0, float(duration_ms))
                if ws_overhead_ms_total > 0:
                    stage_timer.record("compression", ws_overhead_ms_total)

            def _record_ws_compression_timing(name: str, duration_ms: float) -> None:
                ws_compression_timing_totals[name] = ws_compression_timing_totals.get(
                    name, 0.0
                ) + max(0.0, float(duration_ms))

            def _codex_ws_final_strategies(timing: dict[str, float]) -> list[str]:
                prefix = "compression_unit_router_strategy_"
                return [
                    name.removeprefix(prefix)
                    for name, ms in timing.items()
                    if name.startswith(prefix) and ms > 0
                ]

            def _codex_ws_strategy_chain(transforms: list[str]) -> list[str]:
                chain: list[str] = []
                for transform in transforms:
                    if ":" in transform:
                        continue
                    if transform not in chain:
                        chain.append(transform)
                return chain

            def _current_ws_overhead_ms() -> float:
                summary = stage_timer.summary()
                return ws_overhead_ms_total + max(0.0, float(summary.get("memory_context") or 0.0))

            def _ws_dashboard_pipeline_timing(
                *,
                overhead_ms: float,
                ttfb_ms: float,
            ) -> dict[str, float]:
                timing: dict[str, float] = {}
                if overhead_ms > 0:
                    timing["codex_ws.compression"] = overhead_ms
                if ttfb_ms > 0:
                    timing["codex_ws.ttfb"] = ttfb_ms

                for stage_name, total_ms in ws_compression_timing_totals.items():
                    recorded_ms = ws_recorded_compression_timing_totals.get(stage_name, 0.0)
                    delta_ms = max(0.0, total_ms - recorded_ms)
                    if delta_ms > 0:
                        timing[f"codex_ws.{stage_name}"] = delta_ms

                summary = stage_timer.summary()
                for stage_name in (
                    "memory_context",
                    "upstream_connect",
                    "upstream_first_event",
                ):
                    value = summary.get(stage_name)
                    if value is not None and value > 0:
                        timing[f"codex_ws.{stage_name}"] = float(value)
                return timing

            def _prepare_ws_performance_metrics() -> tuple[float, float, dict[str, float]]:
                current_overhead_ms = _current_ws_overhead_ms()
                overhead_delta_ms = max(
                    0.0,
                    current_overhead_ms - ws_recorded_overhead_ms_total,
                )
                ttfb_for_record_ms = (
                    max(0.0, float(ws_ttfb_ms))
                    if ws_ttfb_ms is not None and not ws_recorded_ttfb_ms
                    else 0.0
                )
                return (
                    overhead_delta_ms,
                    ttfb_for_record_ms,
                    _ws_dashboard_pipeline_timing(
                        overhead_ms=overhead_delta_ms,
                        ttfb_ms=ttfb_for_record_ms,
                    ),
                )

            memory_user_id: str | None = None
            memory_request_ctx = None
            # Memory tools this proxy injected on the current response.create.
            memory_tool_names: frozenset[str] = frozenset()
            ws_project_resolver = CodexProjectContextResolver()
            ws_pinned_project_cwd = None
            ws_turn_project_key = classify_project(ws_headers)
            ws_project_scope_required = client == "codex" and (
                is_chatgpt_auth
                or "codex" in str(_header_get(ws_headers, "user-agent") or "").lower()
            )
            ws_turn_project_features_allowed = not ws_project_scope_required
            ws_turn_learning_allowed = not ws_project_scope_required
            ws_first_project_resolution = True
            ws_memory_generation = 0
            ws_memory_response_pending = False
            ws_memory_overlap = False
            ws_project_root_override = (
                getattr(
                    getattr(self.memory_handler, "config", None),
                    "project_root_override",
                    "",
                )
                or getattr(self.config, "memory_project_root_override", "")
                or None
            )
            from headroom.proxy.helpers import get_memory_injection_mode, log_memory_injection
            from headroom.proxy.memory_decision import MemoryDecision
            from headroom.proxy.memory_query import MemoryQuery

            async def _prepare_memory_frame(frame_body: dict[str, Any], frame_raw: str) -> str:
                nonlocal memory_user_id, memory_request_ctx, memory_tool_names
                nonlocal ws_pinned_project_cwd, ws_turn_project_key
                nonlocal ws_turn_project_features_allowed
                nonlocal ws_turn_learning_allowed, ws_first_project_resolution
                nonlocal ws_project_scope_required
                nonlocal ws_memory_generation
                nonlocal ws_memory_response_pending, ws_memory_overlap

                # Without turn IDs on response events, overlapping creates are
                # ambiguous. Keep forwarding, but disable tool interception.
                ws_memory_overlap = ws_memory_overlap or ws_memory_response_pending
                ws_memory_response_pending = True
                ws_memory_generation += 1
                memory_user_id = None
                memory_request_ctx = None
                memory_tool_names = frozenset()
                first_project_resolution = ws_first_project_resolution
                ws_first_project_resolution = False

                resolved_project_root_override = ws_project_root_override
                if client == "codex":
                    # Handshake turn metadata describes only the first frame.
                    # Frame metadata takes precedence, including invalid metadata.
                    containers = ws_project_resolver._body_containers(frame_body)
                    frame_has_project_metadata = any(
                        any(
                            key in container for key in ("cwd", "working_directory", "project_root")
                        )
                        or (
                            "client_metadata" in container
                            and (
                                not isinstance(container["client_metadata"], dict)
                                or any(
                                    key in container["client_metadata"]
                                    for key in (
                                        "thread_id",
                                        "turn_id",
                                        "cwd",
                                        "working_directory",
                                        "project_root",
                                    )
                                )
                            )
                        )
                        for container in containers
                    )
                    project_headers = {
                        key: value
                        for key, value in ws_headers.items()
                        if key.lower() != "x-codex-turn-metadata"
                        or (first_project_resolution and not frame_has_project_metadata)
                    }
                    resolved_project = await ws_project_resolver.resolve_async(
                        headers=project_headers,
                        body=frame_body,
                        pinned_cwd=ws_pinned_project_cwd,
                        project_root_override=ws_project_root_override,
                        key_strategy=project_key_strategy_from_config(
                            getattr(self, "config", None)
                        ),
                    )
                    ws_tags["codex_project_context"] = resolved_project.reason
                    frame_project_scope_required = (
                        ws_project_scope_required or resolved_project.reason != "metadata_missing"
                    )
                    ws_project_scope_required = frame_project_scope_required
                    # The shared TrafficLearner has no per-project state or routing.
                    # Skip scoped turns until a project-scoped learner is available.
                    ws_turn_learning_allowed = not frame_project_scope_required
                    ws_turn_project_features_allowed = (
                        not frame_project_scope_required
                        or resolved_project.cwd is not None
                        or resolved_project.source
                        in {
                            "x-headroom-project-id",
                            "x-headroom-cwd",
                            "configured-project-root",
                        }
                    )
                    if resolved_project.cwd is not None:
                        if ws_pinned_project_cwd is None:
                            ws_pinned_project_cwd = resolved_project.cwd
                        resolved_project_root_override = str(resolved_project.cwd)
                    ws_turn_project_key = classify_project(ws_headers) or (
                        resolved_project.project_key if ws_turn_project_features_allowed else None
                    )

                memory_user_id_candidate = (
                    resolve_memory_identity(websocket)
                    if self.memory_handler and ws_turn_project_features_allowed
                    else None
                )
                ws_response_body = frame_body.get("response", frame_body)
                if memory_user_id_candidate is not None and isinstance(ws_response_body, dict):
                    from headroom.memory.storage_router import (
                        RequestContext as _MemRequestContext,
                    )

                    memory_request_ctx = _MemRequestContext(
                        headers=dict(ws_headers),
                        system_prompt=str(ws_response_body.get("instructions") or ""),
                        base_user_id=memory_user_id_candidate,
                        project_root_override=resolved_project_root_override,
                        key_strategy=project_key_strategy_from_config(
                            getattr(self, "config", None)
                        ),
                    )

                if (
                    first_project_resolution
                    and ws_turn_learning_allowed
                    and isinstance(ws_response_body, dict)
                ):
                    await self._observe_openai_ws_response_create(
                        ws_response_body,
                        seen_call_ids=ws_learner_seen_call_ids,
                        baseline=True,
                        request_id=request_id,
                        request_context=memory_request_ctx,
                    )

                memory_decision = MemoryDecision.decide(
                    headers=ws_headers,
                    memory_handler=(
                        self.memory_handler if ws_turn_project_features_allowed else None
                    ),
                    memory_user_id=memory_user_id_candidate,
                    mode_name=get_memory_injection_mode(),
                )
                memory_decision.apply_to_tags(ws_tags)
                if not ws_turn_project_features_allowed:
                    ws_tags["memory_skip_reason"] = "project_unresolved"
                if not memory_decision.inject:
                    return frame_raw

                memory_user_id = memory_user_id_candidate
                try:
                    if not isinstance(ws_response_body, dict):
                        return frame_raw

                    # Debug: log what Codex sends so we can see the full tool list
                    existing_tool_names = [
                        t.get("name") or t.get("function", {}).get("name", "?")
                        for t in (ws_response_body.get("tools") or [])
                    ]
                    client_declared_ws_tools = bool(
                        ws_response_body.get("tools")
                    ) or _client_can_receive_memory_tools(memory_client)
                    instr_preview = (ws_response_body.get("instructions") or "")[:200]
                    logger.info(
                        f"[{request_id}] WS Memory: Codex tools={existing_tool_names}, "
                        f"instructions_len={len(ws_response_body.get('instructions') or '')}, "
                        f"instructions_preview={instr_preview!r}"
                    )

                    # Inject memory context into instructions
                    if self.memory_handler.config.inject_context and is_cache_mode(
                        getattr(getattr(self, "config", None), "mode", "token")
                    ):
                        from headroom.utils import extract_user_query

                        ws_tags["memory_skip_reason"] = "cache_mode"
                        ws_input = ws_response_body.get("input", "")
                        ws_instructions = ws_response_body.get("instructions")
                        ws_msgs: list[dict[str, Any]] = []
                        if ws_instructions:
                            ws_msgs.append({"role": "system", "content": ws_instructions})
                        if isinstance(ws_input, str) and ws_input:
                            ws_msgs.append({"role": "user", "content": ws_input})
                        log_memory_injection(
                            request_id=request_id,
                            session_id=session_id,
                            decision="skipped_cache_mode",
                            bytes_injected=0,
                            query=extract_user_query(ws_msgs) or "",
                            tags=ws_tags,
                        )
                    elif self.memory_handler.config.inject_context:
                        ws_input = ws_response_body.get("input", "")
                        ws_instructions = ws_response_body.get("instructions")
                        ws_msgs: list[dict[str, Any]] = []
                        if ws_instructions:
                            ws_msgs.append({"role": "system", "content": ws_instructions})
                        if isinstance(ws_input, str) and ws_input:
                            ws_msgs.append({"role": "user", "content": ws_input})
                        # PR-C5: list-typed `input` no longer feeds memory
                        # search via the Python converter — the Rust handler
                        # owns native item-aware processing. Memory context
                        # for list-input WS sessions falls back to the
                        # `instructions` system message only.

                        try:
                            async with stage_timer.measure("memory_context"):
                                memory_context = await asyncio.wait_for(
                                    self.memory_handler.search_and_format_context(
                                        memory_user_id,
                                        ws_msgs,
                                        request_context=memory_request_ctx,
                                        query=MemoryQuery.from_messages(ws_msgs),
                                    ),
                                    timeout=RESPONSES_CONTEXT_SEARCH_TIMEOUT_SECONDS,
                                )
                        except asyncio.TimeoutError:
                            memory_context = None
                            logger.info(
                                f"[{request_id}] WS Memory: Context lookup exceeded "
                                f"{RESPONSES_CONTEXT_SEARCH_TIMEOUT_SECONDS:.1f}s; "
                                f"continuing without it"
                            )
                        if memory_context:
                            # Route memory into ws_response_body["input"]
                            # (the user-input field) rather than
                            # ws_response_body["instructions"] (the
                            # system/cache-hot-zone field). All other
                            # handlers inject at the user-message tail
                            # so the cache prefix bytes stay byte-
                            # stable across turns — invariant I2. The
                            # WS path was the lone outlier writing to
                            # instructions (system); fixed here for
                            # uniformity with sites 1/2/3/4.
                            ws_input_for_inject = ws_response_body.get("input", "")
                            if isinstance(ws_input_for_inject, str):
                                if ws_input_for_inject:
                                    ws_response_body["input"] = (
                                        ws_input_for_inject + "\n\n" + memory_context
                                    )
                                else:
                                    ws_response_body["input"] = memory_context
                                logger.info(
                                    f"[{request_id}] WS Memory: Injected {len(memory_context)} chars "
                                    f"into input tail (string-shaped input)"
                                )
                                log_memory_injection(
                                    request_id=request_id,
                                    session_id=session_id,
                                    decision="injected_live_zone_tail_ws",
                                    bytes_injected=len(memory_context),
                                    query=None,
                                    tags=ws_tags,
                                )
                            else:
                                # List-shaped WS input is owned by the
                                # Rust handler (per PR-C5 comment). The
                                # Python path leaves memory un-injected
                                # for list inputs rather than touching
                                # instructions.
                                logger.info(
                                    f"[{request_id}] WS Memory: list-shaped input — "
                                    f"injection deferred to Rust handler"
                                )

                    # Inject memory tools (Responses API format) — PR-A7 (P0-6).
                    # WS path uses a per-connection UUID; tracker scope is
                    # the WS session (short-lived). Pre-convert to Responses
                    # API format so canonical bytes match the wire format.
                    from headroom.proxy.helpers import (
                        apply_session_sticky_memory_tools as _apply_sticky_mem_tools_ws,
                    )

                    ws_mem_defs_chat = (
                        self.memory_handler.compute_memory_tool_definitions("openai")
                        if self.memory_handler.config.inject_tools and ws_memory_tools_allowed
                        else []
                    )
                    ws_mem_defs_responses: list[dict[str, Any]] = []
                    for t in ws_mem_defs_chat:
                        if t.get("type") == "function" and "function" in t:
                            fn = t["function"]
                            ws_mem_defs_responses.append(
                                {
                                    "type": "function",
                                    "name": fn.get("name"),
                                    "description": fn.get("description", ""),
                                    "parameters": fn.get("parameters", {}),
                                }
                            )
                        else:
                            ws_mem_defs_responses.append(t)

                    client_ws_tools = ws_response_body.get("tools") or []
                    ws_tools, mem_injected = _apply_sticky_mem_tools_ws(
                        provider="openai",
                        session_id=session_id if ws_memory_tools_allowed else None,
                        request_id=request_id,
                        existing_tools=client_ws_tools,
                        memory_tools_to_inject=ws_mem_defs_responses,
                        inject_this_turn=bool(
                            self.memory_handler.config.inject_tools and ws_memory_tools_allowed
                        ),
                        client_declared_tools=client_declared_ws_tools,
                    )
                    if mem_injected:
                        from headroom.proxy.memory_handler import server_memory_tool_names

                        memory_tool_names = server_memory_tool_names(ws_tools, client_ws_tools)
                        ws_response_body["tools"] = ws_tools
                        include = ws_response_body.get("include")
                        if isinstance(include, list):
                            if "reasoning.encrypted_content" not in include:
                                ws_response_body["include"] = [
                                    *include,
                                    "reasoning.encrypted_content",
                                ]
                        elif include is None:
                            ws_response_body["include"] = ["reasoning.encrypted_content"]

                        # Add memory instruction so the model uses
                        # memory tools as persistent cross-session knowledge.
                        mem_instruction = (
                            "\n\n## Memory\n"
                            "You have persistent memory via memory_search and "
                            "memory_save tools. Memory stores knowledge across "
                            "sessions — user info, project details, org context, "
                            "decisions, architecture, conventions, anything worth "
                            "remembering.\n\n"
                            "- ALWAYS call memory_search BEFORE searching files "
                            "when the user asks a question that could be answered "
                            "from prior knowledge.\n"
                            "- Call memory_save to store important facts, decisions, "
                            "or context that would be useful in future sessions.\n"
                            "- Memory is your first source of truth for anything "
                            "not visible in the current conversation."
                        )
                        existing_instr = ws_response_body.get("instructions") or ""
                        ws_response_body["instructions"] = existing_instr + mem_instruction
                        logger.info(
                            f"[{request_id}] WS Memory: Injected memory tools + instruction"
                        )

                    # Write back into envelope if it was wrapped
                    if "response" in frame_body and isinstance(frame_body["response"], dict):
                        frame_body["response"] = ws_response_body
                    else:
                        frame_body = ws_response_body

                    return json.dumps(frame_body)
                except Exception as e:
                    logger.warning(f"[{request_id}] WS Memory injection failed: {e!r}")
                    return frame_raw

            from headroom.telemetry.session import record_images, settle_image_turn

            # Each response.create stages its images under its own key, since
            # the turns' outcomes share this connection's id. Upstream runs
            # each stream_id lane (None: the default lane) first-in, first-out,
            # while different lanes run concurrently and their events
            # interleave. So a create queues its key on its lane,
            # response.created binds the lane's oldest key to that response,
            # and a terminal event settles the key of the response it ends.
            # A create whose stream_id upstream will refuse queues on
            # _WS_MALFORMED_LANE, a name no valid stream_id can take.
            ws_image_queued: dict[str | None, deque[str]] = {}
            # Lane -> key of the response running on it (one at a time).
            ws_image_running: dict[str | None, str] = {}
            # Response id -> its lane, for events that omit stream_id.
            ws_image_lane_of: dict[str, str | None] = {}

            def _ws_lane(frame: Any) -> str | None:
                """The stream_id a server event names, None for the default
                lane (events only ever name valid lanes)."""
                if isinstance(frame, dict):
                    for holder in (frame, frame.get("response")):
                        if isinstance(holder, dict):
                            lane = holder.get("stream_id")
                            if isinstance(lane, str) and lane:
                                return lane
                return None

            def _ws_create_lane(frame: Any) -> str | None:
                """The lane a create queues on: its stream_id, None when it
                omits one, _WS_MALFORMED_LANE when upstream will refuse it."""
                if isinstance(frame, dict):
                    for holder in (frame, frame.get("response")):
                        if isinstance(holder, dict) and holder.get("stream_id") is not None:
                            lane = holder["stream_id"]
                            if isinstance(lane, str) and _WS_STREAM_ID_RE.fullmatch(lane):
                                return lane
                            return _WS_MALFORMED_LANE
                return None

            def _ws_response_id(event: dict[str, Any]) -> str | None:
                response = event.get("response")
                rid = response.get("id") if isinstance(response, dict) else None
                return rid if isinstance(rid, str) and rid else None

            def _ws_dequeue(lane: str | None) -> str | None:
                """Pop the lane's oldest queued key, dropping the lane once
                empty so a connection's many short-lived lanes don't pile up."""
                queue = ws_image_queued.get(lane)
                if not queue:
                    return None
                key = queue.popleft()
                if not queue:
                    del ws_image_queued[lane]
                return key

            def _stage_ws_images(frame: Any, key: str | None = None) -> None:
                """Queue a create's turn on its lane; `key` names a turn that
                stages no images (a memory continuation)."""
                staged = key is None
                if key is None:
                    key = f"{request_id}:turn{ws_response_create_frames}"
                ws_image_queued.setdefault(_ws_create_lane(frame), deque()).append(key)
                create = frame.get("response", frame) if isinstance(frame, dict) else None
                if staged and isinstance(create, dict):
                    record_images(create.get("input"), key)

            def _ws_image_turn_started(event: dict[str, Any]) -> None:
                lane = _ws_lane(event)
                previous = ws_image_running.pop(lane, None)
                if previous is not None:
                    # A lane runs one response at a time: one that never sent a
                    # terminal event has ended and records no outcome.
                    settle_image_turn(previous, None)
                key = _ws_dequeue(lane)
                if key is not None:
                    ws_image_running[lane] = key
                rid = _ws_response_id(event)
                if rid is not None:
                    ws_image_lane_of[rid] = lane

            def _ws_image_turn_ended(event: dict[str, Any]) -> str | None:
                """The key of the turn whose response `event` ends."""
                rid = _ws_response_id(event)
                if rid is not None and rid in ws_image_lane_of:
                    lane = ws_image_lane_of.pop(rid)
                else:
                    lane = _ws_lane(event)
                key = ws_image_running.pop(lane, None)
                if key is None:
                    # Ended without response.created.
                    key = _ws_dequeue(lane)
                return key

            def _ws_image_create_rejected(event: dict[str, Any]) -> None:
                """An error on a lane with no running response rejected that
                lane's oldest create: it gets no response, so drop its images."""
                lane = _ws_lane(event)
                error = event.get("error")
                code = error.get("code") if isinstance(error, dict) else None
                if lane is None and code == "invalid_stream_id":
                    # Upstream cannot name the lane it refused: the refused
                    # create is the oldest with a malformed stream_id. With
                    # none queued, no valid lane is guessed at.
                    lane = _WS_MALFORMED_LANE
                if lane not in ws_image_running:
                    key = _ws_dequeue(lane)
                    if key is not None:
                        settle_image_turn(key, None)

            if first_frame_is_create:
                _stage_ws_images(body)
                first_msg_raw = await _prepare_memory_frame(body, first_msg_raw)
                first_response_body = body.get("response", body)
                current_response_input = _responses_input_to_items(
                    first_response_body.get("input")
                    if isinstance(first_response_body, dict)
                    else None
                )
            # Hot-fix follow-up to PR #406 — inline Rust compression on the
            # WS first frame before forwarding upstream. PR #406 enabled
            # the same call for HTTP /v1/responses; PR-C5's "WS-side
            # compression is a follow-up" note is closed here. Codex
            # subscription users default to WebSocket transport for
            # /v1/responses (proxy-confirmed via #409 reviewer testing),
            # so without this call subscription traffic flows through
            # Headroom uncompressed.
            #
            # The first frame may be either:
            #   • {"type": "response.create", "response": {...payload...}}
            #   • the payload directly (older shapes)
            # We unwrap, compress the inner payload via the PyO3 dispatcher,
            # and re-wrap so both shapes work.
            #
            # Re-parses from `first_msg_raw` rather than reusing `body`
            # because `body` may be partially mutated if memory injection
            # raised an exception above (in which case `first_msg_raw` is
            # the canonical pre-memory bytes that will actually be sent
            # upstream). The PyO3 binding never raises (passthrough on
            # internal errors), but we wrap the call site in try/except
            # anyway so a JSON-shape edge case can never break the WS
            # session.
            first_frame_rewritten = False
            if self.config.optimize and not _ws_bypass:
                _first_frame_compression_elapsed_ms = 0.0
                try:
                    _preflight_started = time.perf_counter()
                    _ws_auth_mode = classify_auth_mode(ws_headers)
                    try:
                        _send_body = json.loads(first_msg_raw)
                    except json.JSONDecodeError:
                        _send_body = None

                    if isinstance(_send_body, dict):
                        _wrapped = "response" in _send_body and isinstance(
                            _send_body["response"], dict
                        )
                        _inner = _send_body["response"] if _wrapped else _send_body
                        _model = (_inner.get("model") if isinstance(_inner, dict) else None) or ""

                        _preflight_ms = (time.perf_counter() - _preflight_started) * 1000.0
                        _record_ws_compression_timing(
                            "compression_preflight_serialization",
                            _preflight_ms,
                        )
                        _record_ws_compression_overhead(_preflight_ms)
                        _compression_started = time.perf_counter()
                        _frame_savings: dict[str, Any] = {}
                        try:
                            await bind_file_session(self, f"ws:{session_id}")
                            (
                                _new_inner,
                                _modified,
                                _ws_saved,
                                _ws_transforms,
                                _ws_reason,
                                _bytes_before,
                                _bytes_after,
                                _ws_attempted_tokens,
                                _ws_compression_timing,
                            ) = await self._compress_openai_responses_payload_in_executor(
                                _inner,
                                model=_model,
                                request_id=request_id,
                                timeout=_codex_ws_compression_timeout_seconds()
                                if client == "codex"
                                else COMPRESSION_TIMEOUT_SECONDS,
                                client=client,
                                keep_tool_schemas=codex_identified,
                                savings_tags=_frame_savings,
                                conversation=turn_conversation_key(
                                    _inner, session_id=_responses_session_header(ws_headers)
                                ),
                            )
                            for _timing_name, _timing_ms in _ws_compression_timing.items():
                                _record_ws_compression_timing(_timing_name, _timing_ms)
                        finally:
                            _first_frame_compression_elapsed_ms = (
                                time.perf_counter() - _compression_started
                            ) * 1000.0
                            _record_ws_compression_timing(
                                "compression_executor_wait_run",
                                _first_frame_compression_elapsed_ms,
                            )
                            _record_ws_compression_overhead(_first_frame_compression_elapsed_ms)
                        record_frame = getattr(
                            getattr(self, "metrics", None), "record_codex_ws_frame", None
                        )
                        if record_frame is not None:
                            record_frame(
                                elapsed_ms=_first_frame_compression_elapsed_ms,
                                bytes_before=_bytes_before,
                                bytes_after=_bytes_after,
                                attempted_tokens=_ws_attempted_tokens,
                                tokens_saved=_ws_saved,
                                modified=_modified,
                                strategy_chain=_codex_ws_strategy_chain(_ws_transforms),
                                final_strategies=_codex_ws_final_strategies(_ws_compression_timing),
                            )
                        # Record transform labels even when the frame bytes are
                        # unchanged: control-arm output-shaper labels
                        # (output_shaper:control:*) must reach the outcome
                        # ledger for A/B baseline accounting.
                        for _t in _ws_transforms:
                            if _t not in transforms_applied:
                                transforms_applied.append(_t)
                        if _modified:
                            if isinstance(_new_inner, dict):
                                _rewrite_started = time.perf_counter()
                                if _wrapped:
                                    _send_body["response"] = _new_inner
                                else:
                                    _send_body = _new_inner
                                first_msg_raw = json.dumps(_send_body)
                                _rewrite_ms = (time.perf_counter() - _rewrite_started) * 1000.0
                                _record_ws_compression_timing(
                                    "compression_payload_rewrite_json_dump",
                                    _rewrite_ms,
                                )
                                _record_ws_compression_overhead(_rewrite_ms)
                                tokens_saved += int(_ws_saved)
                                accumulate_savings(
                                    ws_turn_savings, savings_from_tags(_frame_savings)
                                )
                                accumulate_tool_schema_tags(ws_turn_tool_tags, _frame_savings)
                                ws_conversation_tokens_saved = int(_ws_saved)
                                ws_conversation_key = savings_conversation_key(
                                    _send_body, session_id=ws_savings_identity
                                )
                                ws_frame_conversation = (
                                    ws_conversation_key,
                                    ws_conversation_tokens_saved,
                                )
                                attempted_input_tokens_total += int(_ws_attempted_tokens)
                                logger.info(
                                    "[%s] WS /v1/responses compressed "
                                    "%d→%d bytes (%d tokens saved, "
                                    "auth_mode=%s, transforms=%s)",
                                    request_id,
                                    _bytes_before,
                                    _bytes_after,
                                    int(_ws_saved),
                                    _ws_auth_mode.value,
                                    transforms_applied,
                                )
                                ws_frames_compressed += 1
                                first_frame_rewritten = True
                        else:
                            _log_ws_passthrough(
                                _ws_reason or "no_compression",
                                frame_index=1,
                                raw_bytes=_bytes_before,
                                frame_type=str(_send_body.get("type") or "response.create"),
                                model=_model or "unknown",
                            )
                    else:
                        _log_ws_passthrough(
                            "first_frame_non_json",
                            frame_index=1,
                            raw_bytes=len(first_msg_raw.encode("utf-8", errors="replace")),
                            frame_type="unknown",
                        )
                except Exception as _ce:
                    _ws_frame_bytes = len(first_msg_raw.encode("utf-8", errors="replace"))
                    if _first_frame_compression_elapsed_ms > 0:
                        record_frame = getattr(
                            getattr(self, "metrics", None), "record_codex_ws_frame", None
                        )
                        if record_frame is not None:
                            record_frame(
                                elapsed_ms=_first_frame_compression_elapsed_ms,
                                bytes_before=_ws_frame_bytes,
                                failed=True,
                            )
                    _timeout_failure = isinstance(_ce, asyncio.TimeoutError)
                    logger.warning(
                        f"[{request_id}] WS /v1/responses compression "
                        f"{'timed out' if _timeout_failure else 'failed'} "
                        f"(bytes={_ws_frame_bytes}): {type(_ce).__name__}: {_ce}"
                    )
                    _log_ws_passthrough(
                        "compression_timeout" if _timeout_failure else "compression_exception",
                        frame_index=1,
                        raw_bytes=_ws_frame_bytes,
                        frame_type="response.create" if body else "unknown",
                        model=str(body.get("model") or "unknown")
                        if isinstance(body, dict)
                        else "unknown",
                    )
                    # Fail-closed protection (default): refuse to forward
                    # oversized frames after a compression failure. Forwarding
                    # the original to the upstream would cause a
                    # context-window-exceeded response that the client
                    # (e.g. Codex) cannot recover from, because Headroom's
                    # earlier successful compressions hid the cumulative
                    # context pressure from the client's auto-compaction
                    # heuristic. Close the client WS with 1009 instead so the
                    # client gets a clear "compact and retry" signal.
                    # See helpers.decide_compression_failure_action for the
                    # decision matrix and env-var overrides.
                    from headroom.proxy.helpers import (
                        decide_compression_failure_action,
                    )

                    _ws_action = decide_compression_failure_action(
                        _ce,
                        _ws_frame_bytes,
                        client=client,
                    )
                    if _ws_action.refuse:
                        logger.error(
                            "[%s] WS /v1/responses REFUSING to forward "
                            "frame after compression failure "
                            "(reason=%s, bytes=%d); closing client "
                            "websocket with 1009 so client can compact "
                            "context and retry. To restore legacy "
                            "passthrough behaviour set "
                            "HEADROOM_WS_FAIL_OPEN_ON_COMPRESSION_FAILURE=1.",
                            request_id,
                            _ws_action.reason,
                            _ws_action.frame_bytes,
                        )
                        termination_cause = "compression_refused"
                        with contextlib.suppress(Exception):
                            await websocket.close(
                                code=1009,
                                reason=(
                                    "headroom: compression "
                                    f"{_ws_action.reason} — please "
                                    "compact context and retry"
                                ),
                            )
                        return
            else:
                _log_ws_passthrough(
                    "bypass_header" if _ws_bypass else "optimize_disabled",
                    frame_index=1,
                    raw_bytes=len(first_msg_raw.encode("utf-8", errors="replace")),
                    frame_type="response.create" if body else "unknown",
                    model=str(body.get("model") or "unknown")
                    if isinstance(body, dict)
                    else "unknown",
                )

            if not _ws_bypass:
                (
                    first_msg_raw,
                    _shape_modified,
                    _shape_labels,
                    _shape_reason,
                ) = _shape_openai_response_create_frame(
                    first_msg_raw,
                    input_tokens=_openai_response_create_frame_input_tokens(
                        first_msg_raw,
                        self.openai_provider,
                    ),
                    conversation_key=f"ws:{session_id}",
                    output_shaper_enabled=(shaper_enabled_for(getattr(self, "config", None))),
                )
                _append_unique_transforms(transforms_applied, _shape_labels)
                if _shape_modified:
                    if not first_frame_rewritten:
                        ws_frames_compressed += 1
                        first_frame_rewritten = True
                    logger.info(
                        "[%s] WS /v1/responses output shaping frame=%d labels=%s",
                        request_id,
                        1,
                        _shape_labels,
                    )

            first_msg_raw = _normalize_ws_response_create_for_upstream(first_msg_raw)
            try:
                final_first_body = json.loads(first_msg_raw)
            except json.JSONDecodeError:
                final_first_body = None
            if isinstance(final_first_body, dict):
                final_first_response = final_first_body.get("response", final_first_body)
                if isinstance(final_first_response, dict):
                    current_response_template = dict(final_first_response)
                    current_response_template.pop("input", None)
                    current_response_template.pop("previous_response_id", None)
                    current_response_input = _responses_input_to_items(
                        final_first_response.get("input")
                    )
            _first_upstream_body: Any = None
            try:
                _first_upstream_body = json.loads(first_msg_raw)
            except json.JSONDecodeError:
                _first_upstream_body = None
            capture_codex_wire_debug(
                "ws_upstream_first_frame",
                request_id=request_id,
                session_id=session_id,
                transport="websocket",
                direction="headroom_to_upstream",
                url=upstream_url,
                body=_first_upstream_body,
                raw_text=None if _first_upstream_body is not None else first_msg_raw,
                metadata={
                    "frame": 1,
                    "tokens_saved": tokens_saved,
                    "transforms_applied": transforms_applied,
                },
            )

            if ws_connected:
                cost_tracker = self.cost_tracker
                if cost_tracker:
                    allowed, _ = cost_tracker.check_budget()
                    if not allowed:
                        logger.warning(
                            "event=websocket_budget_exceeded request_id=%s session_id=%s frame=1",
                            request_id,
                            session_id,
                        )
                        termination_cause = "budget_exceeded"
                        with contextlib.suppress(Exception):
                            await websocket.close(
                                code=1008,
                                reason=cost_tracker.budget_denial_detail()[:120],
                            )
                        with contextlib.suppress(Exception):
                            await upstream.close()
                        return
                async with upstream:

                    async def _send_upstream(payload: str) -> None:
                        nonlocal upstream_close_code
                        try:
                            await upstream.send(payload)
                        except Exception as exc:
                            upstream_close_code = getattr(upstream, "close_code", None) or getattr(
                                getattr(exc, "rcvd", None), "code", None
                            )
                            raise
                        self._notify_ws_upstream_observers(upstream_url, upstream_headers, payload)

                    if first_frame_is_create:
                        ws_measures.sent(_ws_frame(), _ws_create_lane(body))
                    await _send_upstream(_strip_codex_lite_metadata(first_msg_raw))

                    # Unit 3: flag the upstream side flips on seeing
                    # ``response.completed`` so the outer cause
                    # classifier can prefer it over the raw
                    # "upstream iterator ended" default.
                    response_completed_seen = False
                    # Captures the first exception surfaced by the
                    # inner relay ``except`` blocks so the outer
                    # classifier can still tell ``upstream_error``
                    # from ``upstream_disconnect`` / ``response_completed``
                    # even though the halves swallow and log.
                    upstream_relay_error: BaseException | None = None
                    client_relay_error: BaseException | None = None
                    closing_client_from_upstream = False

                    async def _maybe_compress_response_create_frame(
                        raw_msg: str,
                        *,
                        frame_index: int,
                    ) -> tuple[str, bool, str | None]:
                        """Compress a single client→upstream frame
                        when its `type` is `response.create`. Other
                        event types (response.cancel, session.update,
                        etc.) pass through unchanged. Errors are
                        warned and the safest frame available is returned —
                        fail loud in logs, fail safe on the wire.
                        Updates outer-scope ``tokens_saved``,
                        ``transforms_applied``, and
                        ``ws_frames_compressed`` so the session-end
                        log reports cumulative savings across all
                        frames in the WS session.
                        """
                        nonlocal tokens_saved, transforms_applied, attempted_input_tokens_total
                        nonlocal ws_conversation_key, ws_conversation_tokens_saved
                        nonlocal ws_frame_conversation
                        nonlocal ws_frames_compressed
                        _preflight_started = time.perf_counter()
                        try:
                            parsed_frame = json.loads(raw_msg)
                        except json.JSONDecodeError:
                            _log_ws_passthrough(
                                "non_json",
                                frame_index=frame_index,
                                raw_bytes=len(raw_msg.encode("utf-8", errors="replace")),
                            )
                            return raw_msg, False, "non_json"
                        if (
                            not isinstance(parsed_frame, dict)
                            or parsed_frame.get("type") != "response.create"
                        ):
                            _log_ws_passthrough(
                                "not_response_create",
                                frame_index=frame_index,
                                raw_bytes=len(raw_msg.encode("utf-8", errors="replace")),
                                frame_type=(
                                    parsed_frame.get("type")
                                    if isinstance(parsed_frame, dict)
                                    else type(parsed_frame).__name__
                                ),
                            )
                            return raw_msg, False, "not_response_create"
                        wrapped_frame = isinstance(parsed_frame.get("response"), dict)
                        inner_payload = parsed_frame["response"] if wrapped_frame else parsed_frame
                        if not isinstance(inner_payload, dict):
                            _log_ws_passthrough(
                                "invalid_inner_payload",
                                frame_index=frame_index,
                                raw_bytes=len(raw_msg.encode("utf-8", errors="replace")),
                                frame_type="response.create",
                            )
                            return raw_msg, False, "invalid_inner_payload"
                        # Learn from this turn's newly appended tool results.
                        # Dedup against the per-connection baseline so the
                        # replayed transcript prefix is not re-counted.
                        if ws_turn_learning_allowed:
                            await self._observe_openai_ws_response_create(
                                inner_payload,
                                seen_call_ids=ws_learner_seen_call_ids,
                                baseline=False,
                                request_id=request_id,
                                request_context=memory_request_ctx,
                            )
                        store_forced = _ensure_chatgpt_responses_store_false(
                            inner_payload,
                            is_chatgpt_auth=is_chatgpt_auth,
                        )
                        raw_after_store = raw_msg
                        if store_forced:
                            raw_after_store = json.dumps(parsed_frame)
                            logger.info(
                                "[%s] WS Responses: forced store=false for ChatGPT auth frame=%d",
                                request_id,
                                frame_index,
                            )
                        if _ws_bypass:
                            _log_ws_passthrough(
                                "bypass_header",
                                frame_index=frame_index,
                                raw_bytes=len(raw_after_store.encode("utf-8", errors="replace")),
                                frame_type="response.create",
                                model=str(inner_payload.get("model") or "unknown"),
                            )
                            return (
                                raw_after_store,
                                store_forced,
                                "chatgpt_store_false" if store_forced else "bypass_header",
                            )
                        if ws_tool_context_exhausted or not self.config.optimize:
                            passthrough_reason = (
                                "tool_context_limit"
                                if ws_tool_context_exhausted
                                else "optimize_disabled"
                            )
                            _log_ws_passthrough(
                                passthrough_reason,
                                frame_index=frame_index,
                                raw_bytes=len(raw_after_store.encode("utf-8", errors="replace")),
                                frame_type="response.create",
                                model=str(inner_payload.get("model") or "unknown"),
                            )
                            return (
                                raw_after_store,
                                store_forced,
                                "chatgpt_store_false" if store_forced else passthrough_reason,
                            )
                        frame_compression_elapsed_ms = 0.0
                        try:
                            model_for_frame = inner_payload.get("model") or ""
                            _frame_auth_mode = classify_auth_mode(ws_headers)
                            _preflight_ms = (time.perf_counter() - _preflight_started) * 1000.0
                            _record_ws_compression_timing(
                                "compression_preflight_serialization",
                                _preflight_ms,
                            )
                            _record_ws_compression_overhead(_preflight_ms)
                            _compression_started = time.perf_counter()
                            frame_savings: dict[str, Any] = {}
                            try:
                                await bind_file_session(self, f"ws:{session_id}")
                                (
                                    new_inner,
                                    modified,
                                    frame_saved,
                                    frame_transforms,
                                    frame_reason,
                                    bytes_before,
                                    bytes_after,
                                    frame_attempted_tokens,
                                    frame_compression_timing,
                                ) = await self._compress_openai_responses_payload_in_executor(
                                    inner_payload,
                                    model=model_for_frame,
                                    request_id=request_id,
                                    timeout=_codex_ws_compression_timeout_seconds()
                                    if client == "codex"
                                    else COMPRESSION_TIMEOUT_SECONDS,
                                    client=client,
                                    keep_tool_schemas=codex_identified,
                                    savings_tags=frame_savings,
                                    conversation=turn_conversation_key(
                                        inner_payload,
                                        session_id=_responses_session_header(ws_headers),
                                    ),
                                    tool_names_by_call_id=dict(ws_tool_names_by_call_id),
                                )
                                for _timing_name, _timing_ms in frame_compression_timing.items():
                                    _record_ws_compression_timing(_timing_name, _timing_ms)
                            except asyncio.TimeoutError as _frame_err:
                                frame_compression_elapsed_ms = (
                                    time.perf_counter() - _compression_started
                                ) * 1000.0
                                if frame_compression_elapsed_ms > 0:
                                    record_frame = getattr(
                                        getattr(self, "metrics", None),
                                        "record_codex_ws_frame",
                                        None,
                                    )
                                    if record_frame is not None:
                                        record_frame(
                                            elapsed_ms=frame_compression_elapsed_ms,
                                            bytes_before=len(
                                                raw_msg.encode("utf-8", errors="replace")
                                            ),
                                            failed=True,
                                        )
                                logger.warning(
                                    "[%s] WS /v1/responses frame compression "
                                    "timed out; forwarding original: %s: %s",
                                    request_id,
                                    type(_frame_err).__name__,
                                    _frame_err,
                                )
                                _log_ws_passthrough(
                                    "compression_timeout",
                                    frame_index=frame_index,
                                    raw_bytes=len(raw_msg.encode("utf-8", errors="replace")),
                                    frame_type="response.create",
                                    model=str(inner_payload.get("model") or "unknown"),
                                )
                                return raw_msg, False, "compression_timeout"
                            finally:
                                frame_compression_elapsed_ms = (
                                    time.perf_counter() - _compression_started
                                ) * 1000.0
                                _record_ws_compression_timing(
                                    "compression_executor_wait_run",
                                    frame_compression_elapsed_ms,
                                )
                                _record_ws_compression_overhead(frame_compression_elapsed_ms)
                            record_frame = getattr(
                                getattr(self, "metrics", None),
                                "record_codex_ws_frame",
                                None,
                            )
                            if record_frame is not None:
                                record_frame(
                                    elapsed_ms=frame_compression_elapsed_ms,
                                    bytes_before=bytes_before,
                                    bytes_after=bytes_after,
                                    attempted_tokens=frame_attempted_tokens,
                                    tokens_saved=frame_saved,
                                    modified=modified,
                                    strategy_chain=_codex_ws_strategy_chain(frame_transforms),
                                    final_strategies=_codex_ws_final_strategies(
                                        frame_compression_timing
                                    ),
                                )
                        except Exception as _frame_err:
                            if frame_compression_elapsed_ms > 0:
                                record_frame = getattr(
                                    getattr(self, "metrics", None),
                                    "record_codex_ws_frame",
                                    None,
                                )
                                if record_frame is not None:
                                    record_frame(
                                        elapsed_ms=frame_compression_elapsed_ms,
                                        bytes_before=len(raw_msg.encode("utf-8", errors="replace")),
                                        failed=True,
                                    )
                            logger.warning(
                                "[%s] WS /v1/responses frame compression "
                                "failed; forwarding original: %s: %s",
                                request_id,
                                type(_frame_err).__name__,
                                _frame_err,
                            )
                            _log_ws_passthrough(
                                "compression_exception",
                                frame_index=frame_index,
                                raw_bytes=len(raw_after_store.encode("utf-8", errors="replace")),
                                frame_type="response.create",
                                model=str(inner_payload.get("model") or "unknown"),
                            )
                            return (
                                raw_after_store,
                                store_forced,
                                "chatgpt_store_false" if store_forced else "compression_exception",
                            )
                        # Record transform labels even when the frame bytes are
                        # unchanged: control-arm output-shaper labels
                        # (output_shaper:control:*) must reach the outcome
                        # ledger for A/B baseline accounting.
                        for t in frame_transforms:
                            if t not in transforms_applied:
                                transforms_applied.append(t)
                        if not modified:
                            reason = frame_reason or "no_compression"
                            _log_ws_passthrough(
                                reason,
                                frame_index=frame_index,
                                raw_bytes=len(raw_after_store.encode("utf-8", errors="replace")),
                                frame_type="response.create",
                                model=str(inner_payload.get("model") or "unknown"),
                            )
                            return (
                                raw_after_store,
                                store_forced,
                                "chatgpt_store_false" if store_forced else reason,
                            )
                        if not isinstance(new_inner, dict):
                            _log_ws_passthrough(
                                "compressed_payload_not_dict",
                                frame_index=frame_index,
                                raw_bytes=len(raw_after_store.encode("utf-8", errors="replace")),
                                frame_type="response.create",
                                model=str(inner_payload.get("model") or "unknown"),
                            )
                            return (
                                raw_after_store,
                                store_forced,
                                "chatgpt_store_false"
                                if store_forced
                                else "compressed_payload_not_dict",
                            )
                        _ensure_chatgpt_responses_store_false(
                            new_inner,
                            is_chatgpt_auth=is_chatgpt_auth,
                        )
                        if wrapped_frame:
                            _rewrite_started = time.perf_counter()
                            parsed_frame["response"] = new_inner
                            rewritten = json.dumps(parsed_frame)
                        else:
                            _rewrite_started = time.perf_counter()
                            rewritten = json.dumps(new_inner)
                        _rewrite_ms = (time.perf_counter() - _rewrite_started) * 1000.0
                        _record_ws_compression_timing(
                            "compression_payload_rewrite_json_dump",
                            _rewrite_ms,
                        )
                        _record_ws_compression_overhead(_rewrite_ms)
                        tokens_saved += int(frame_saved)
                        accumulate_savings(ws_turn_savings, savings_from_tags(frame_savings))
                        accumulate_tool_schema_tags(ws_turn_tool_tags, frame_savings)
                        ws_conversation_tokens_saved = int(frame_saved)
                        ws_conversation_key = savings_conversation_key(
                            new_inner, session_id=ws_savings_identity
                        )
                        ws_frame_conversation = (ws_conversation_key, ws_conversation_tokens_saved)
                        attempted_input_tokens_total += int(frame_attempted_tokens)
                        ws_frames_compressed += 1
                        logger.info(
                            "[%s] WS /v1/responses frame compressed "
                            "%d→%d bytes (%d tokens saved, "
                            "auth_mode=%s, frame=%d)",
                            request_id,
                            bytes_before,
                            bytes_after,
                            int(frame_saved),
                            _frame_auth_mode.value,
                            ws_frames_compressed,
                        )
                        return rewritten, True, frame_reason or "compressed"

                    async def _client_to_upstream() -> None:
                        nonlocal client_relay_error, ws_response_create_frames
                        nonlocal ws_client_frames_total, ws_cancel_frames
                        nonlocal ws_frames_compressed
                        nonlocal ws_last_client_frame_type, ws_client_disconnect_seen
                        nonlocal client_close_code
                        nonlocal current_response_input
                        nonlocal current_response_template
                        nonlocal termination_cause
                        client_frame_index = 1
                        try:
                            while True:
                                msg = await websocket.receive_text()
                                client_frame_index += 1
                                ws_client_frames_total += 1
                                if session_handle is not None:
                                    session_handle.mark_activity()
                                _inbound_frame_body: Any = None
                                try:
                                    _inbound_frame_body = json.loads(msg)
                                except json.JSONDecodeError:
                                    _inbound_frame_body = None
                                ws_last_client_frame_type = (
                                    str(_inbound_frame_body.get("type") or "unknown")
                                    if isinstance(_inbound_frame_body, dict)
                                    else "non_json"
                                )
                                if ws_last_client_frame_type == "response.cancel":
                                    ws_cancel_frames += 1
                                    logger.info(
                                        "[%s] WS client sent response.cancel "
                                        "session_id=%s frame=%d cancels=%d",
                                        request_id,
                                        session_id,
                                        client_frame_index,
                                        ws_cancel_frames,
                                    )
                                else:
                                    logger.debug(
                                        "[%s] WS client frame session_id=%s frame=%d type=%s",
                                        request_id,
                                        session_id,
                                        client_frame_index,
                                        ws_last_client_frame_type,
                                    )
                                capture_codex_wire_debug(
                                    "ws_inbound_client_frame",
                                    request_id=request_id,
                                    session_id=session_id,
                                    transport="websocket",
                                    direction="client_to_headroom",
                                    url=_ws_url,
                                    body=_inbound_frame_body,
                                    raw_text=None if _inbound_frame_body is not None else msg,
                                    metadata={"frame": client_frame_index},
                                )
                                if (
                                    isinstance(_inbound_frame_body, dict)
                                    and _inbound_frame_body.get("type") == "response.create"
                                ):
                                    cost_tracker = self.cost_tracker
                                    if cost_tracker:
                                        allowed, _ = cost_tracker.check_budget()
                                        if not allowed:
                                            logger.warning(
                                                "event=websocket_budget_exceeded request_id=%s session_id=%s frame=%d",
                                                request_id,
                                                session_id,
                                                client_frame_index,
                                            )
                                            termination_cause = "budget_exceeded"
                                            with contextlib.suppress(Exception):
                                                await websocket.close(
                                                    code=1008,
                                                    reason=cost_tracker.budget_denial_detail()[
                                                        :120
                                                    ],
                                                )
                                            return
                                    ws_response_create_frames += 1
                                    inbound_response = _inbound_frame_body.get(
                                        "response", _inbound_frame_body
                                    )
                                    if not _ws_bypass and await self._run_ws_create_hooks(
                                        _inbound_frame_body, ws_headers, session_id
                                    ):
                                        msg = json.dumps(_inbound_frame_body)
                                    current_response_input = _responses_input_to_items(
                                        inbound_response.get("input")
                                        if isinstance(inbound_response, dict)
                                        else None
                                    )
                                    _stage_ws_images(_inbound_frame_body)
                                    msg = await _prepare_memory_frame(_inbound_frame_body, msg)
                                (
                                    msg,
                                    _frame_modified,
                                    _frame_reason,
                                ) = await _maybe_compress_response_create_frame(
                                    msg,
                                    frame_index=client_frame_index,
                                )
                                if not _ws_bypass:
                                    (
                                        msg,
                                        _shape_modified,
                                        _shape_labels,
                                        _shape_reason,
                                    ) = _shape_openai_response_create_frame(
                                        msg,
                                        input_tokens=_openai_response_create_frame_input_tokens(
                                            msg,
                                            self.openai_provider,
                                        ),
                                        conversation_key=f"ws:{session_id}",
                                        output_shaper_enabled=(
                                            shaper_enabled_for(getattr(self, "config", None))
                                        ),
                                    )
                                    _append_unique_transforms(
                                        transforms_applied,
                                        _shape_labels,
                                    )
                                    if _shape_modified:
                                        if not _frame_modified:
                                            ws_frames_compressed += 1
                                        _frame_modified = True
                                        logger.info(
                                            "[%s] WS /v1/responses output shaping frame=%d labels=%s",
                                            request_id,
                                            client_frame_index,
                                            _shape_labels,
                                        )

                                msg = _normalize_ws_response_create_for_upstream(msg)
                                if ws_last_client_frame_type == "response.create":
                                    try:
                                        outbound_body = json.loads(msg)
                                        outbound_body = (
                                            outbound_body.get("response", outbound_body)
                                            if isinstance(outbound_body, dict)
                                            else {}
                                        )
                                        if isinstance(outbound_body, dict):
                                            current_response_template = dict(outbound_body)
                                            current_response_template.pop("input", None)
                                            current_response_template.pop(
                                                "previous_response_id", None
                                            )
                                        candidate_input = _responses_input_to_items(
                                            outbound_body.get("input")
                                        )
                                        if candidate_input:
                                            current_response_input = candidate_input
                                    except (json.JSONDecodeError, AttributeError, TypeError):
                                        current_response_input = []
                                _outbound_frame_body: Any = None
                                try:
                                    _outbound_frame_body = json.loads(msg)
                                except json.JSONDecodeError:
                                    _outbound_frame_body = None
                                capture_codex_wire_debug(
                                    "ws_upstream_client_frame",
                                    request_id=request_id,
                                    session_id=session_id,
                                    transport="websocket",
                                    direction="headroom_to_upstream",
                                    url=upstream_url,
                                    body=_outbound_frame_body,
                                    raw_text=None if _outbound_frame_body is not None else msg,
                                    metadata={
                                        "frame": client_frame_index,
                                        "tokens_saved_total": tokens_saved,
                                        "transforms_applied": transforms_applied,
                                    },
                                )
                                if ws_last_client_frame_type == "response.create":
                                    ws_measures.sent(
                                        _ws_frame(), _ws_create_lane(_inbound_frame_body)
                                    )
                                await _send_upstream(_strip_codex_lite_metadata(msg))
                        except asyncio.CancelledError:
                            # Explicit cancel from the outer
                            # orchestrator — re-raise so
                            # ``t.cancelled()`` and ``t.exception()``
                            # behave correctly in the caller.
                            raise
                        except Exception as relay_err:
                            # Surface real errors to the classifier
                            # without re-raising (existing fork
                            # behavior: log and return so the
                            # partner task can be cancelled
                            # deterministically).
                            if "WebSocketDisconnect" not in type(relay_err).__name__:
                                client_relay_error = relay_err
                                logger.debug(
                                    f"[{request_id}] WS client→upstream relay ended: {relay_err}"
                                )
                            else:
                                ws_client_disconnect_seen = True
                                if not closing_client_from_upstream:
                                    client_close_code = getattr(relay_err, "code", None)
                                logger.info(
                                    "[%s] WS client disconnected session_id=%s "
                                    "frames=%d cancels=%d last_type=%s",
                                    request_id,
                                    session_id,
                                    ws_client_frames_total,
                                    ws_cancel_frames,
                                    ws_last_client_frame_type,
                                )
                            with contextlib.suppress(Exception):
                                await upstream.close()

                    async def _upstream_to_client() -> None:
                        """Relay upstream→client with transparent memory tool handling.

                        Uses a buffer-then-decide approach:
                        1. Buffer events until the first non-reasoning output item arrives
                        2. If a memory tool arrives, suppress the response and execute it
                           silently before sending a stateless continuation upstream
                        3. Flush ordinary output as soon as the response is known not to
                           begin with a reasoning-only prelude
                        4. Continuation response events are relayed to Codex seamlessly

                        This prevents orphaned response.created events from confusing Codex.
                        """
                        # Unit 3: surface response.completed observation
                        # to the outer scope so the termination-cause
                        # classifier can prefer ``response_completed``
                        # over ``upstream_disconnect``.
                        nonlocal response_completed_seen
                        nonlocal upstream_relay_error
                        nonlocal client_close_code, upstream_close_code
                        nonlocal closing_client_from_upstream
                        nonlocal ws_memory_response_pending
                        nonlocal ws_input_tokens_total, ws_output_tokens_total
                        nonlocal ws_cache_read_tokens_total, ws_cache_write_tokens_total
                        nonlocal ws_uncached_input_tokens_total, ws_cache_inferred
                        nonlocal ws_recorded_input_tokens_total
                        nonlocal ws_recorded_output_tokens_total
                        nonlocal ws_recorded_cache_read_tokens_total
                        nonlocal ws_recorded_cache_write_tokens_total
                        nonlocal ws_recorded_uncached_input_tokens_total
                        nonlocal ws_recorded_overhead_ms_total, ws_recorded_ttfb_ms
                        nonlocal ws_upstream_frames_total, ws_last_upstream_frame_type
                        nonlocal ws_ttfb_ms
                        nonlocal current_response_input

                        # Per-response state (reset after each response.completed)
                        event_buffer: list[str] = []
                        decided = False
                        suppress_response = False
                        pending_fcs: list[dict[str, Any]] = []
                        response_output_items: list[dict[str, Any]] = []
                        response_memory_generation = ws_memory_generation
                        response_memory_user_id = memory_user_id
                        response_memory_request_ctx = memory_request_ctx
                        response_memory_tool_names = memory_tool_names
                        response_input = list(current_response_input)
                        response_template = dict(current_response_template)

                        def _reset() -> None:
                            nonlocal decided, suppress_response
                            event_buffer.clear()
                            decided = False
                            suppress_response = False
                            pending_fcs.clear()
                            response_output_items.clear()

                        response_started_ms: float | None = None
                        # Image turn of the response the current terminal
                        # event ends, settled with that response's outcome.
                        ended_image_turn: str | None = None
                        completed_response_model = "unknown"
                        # Output of hidden memory-tool completions, waiting for
                        # the continuation's final completion: the output-savings
                        # ledger observes the logical turn once, not per request.
                        hidden_output_tokens = 0

                        async def _record_ws_response_metrics(hidden: bool = False) -> None:
                            """Record one completed Responses turn on long-lived WS sessions.

                            ``hidden`` marks a memory-tool completion Headroom
                            answers itself: billed and booked like any request,
                            but its output joins the final completion's ledger
                            observation instead of being a sample of its own.
                            """
                            nonlocal hidden_output_tokens
                            nonlocal ws_recorded_input_tokens_total
                            nonlocal ws_recorded_output_tokens_total
                            nonlocal ws_recorded_cache_read_tokens_total
                            nonlocal ws_recorded_cache_write_tokens_total
                            nonlocal ws_recorded_uncached_input_tokens_total
                            nonlocal ws_recorded_overhead_ms_total, ws_recorded_ttfb_ms

                            if ended_image_turn is not None:
                                settle_image_turn(ended_image_turn, request_id)
                            input_delta = ws_input_tokens_total - ws_recorded_input_tokens_total
                            output_delta = ws_output_tokens_total - ws_recorded_output_tokens_total
                            cache_read_delta = (
                                ws_cache_read_tokens_total - ws_recorded_cache_read_tokens_total
                            )
                            cache_write_delta = (
                                ws_cache_write_tokens_total - ws_recorded_cache_write_tokens_total
                            )
                            uncached_delta = (
                                ws_uncached_input_tokens_total
                                - ws_recorded_uncached_input_tokens_total
                            )
                            # The frame whose response just completed with
                            # usage, plus the savings of every frame deferred
                            # before it (_WsTurnMeasures). A response without
                            # usage books none: its frame was deferred.
                            booking = ws_measures.take_completed()
                            saved_delta = booking.saved if booking else 0
                            attempted_delta = booking.attempted if booking else 0
                            booking_key, booking_total = (
                                booking.conversation
                                if booking and booking.conversation
                                else (None, None)
                            )
                            shaped_output: int | None = None
                            if hidden:
                                hidden_output_tokens += max(0, output_delta)
                            elif hidden_output_tokens:
                                shaped_output = hidden_output_tokens + max(0, output_delta)
                                hidden_output_tokens = 0
                            (
                                overhead_delta_ms,
                                ttfb_for_record_ms,
                                dashboard_pipeline_timing,
                            ) = _prepare_ws_performance_metrics()
                            if (
                                input_delta <= 0
                                and output_delta <= 0
                                and cache_read_delta <= 0
                                and cache_write_delta <= 0
                                and uncached_delta <= 0
                                and saved_delta <= 0
                                and attempted_delta <= 0
                                and overhead_delta_ms <= 0
                                and ttfb_for_record_ms <= 0
                            ):
                                return

                            model_for_metrics = completed_response_model
                            latency_ms = (
                                (time.perf_counter() * 1000.0 - response_started_ms)
                                if response_started_ms is not None
                                else 0.0
                            )
                            # Per-turn record: delta values capture
                            # this turn's contribution since the
                            # Codex WS handler accumulates session
                            # totals. Pre-refactor this site
                            # emitted only metrics + cost_tracker
                            # — no RequestLog, no PERF — so Codex
                            # traffic was invisible to
                            # ``headroom perf`` and the recent-
                            # requests feed. Funnel restores all
                            # four effects uniformly per turn. Per-
                            # turn outcomes carry ``ws_tags`` (the
                            # `x-headroom-tag-*` headers extracted
                            # at the WS upgrade) so dashboards can
                            # slice WS turns by tag — same surface
                            # as HTTP turns.
                            # Rows and tool-schema tags travel with their frame,
                            # like ``saved_delta``. Labels are per turn: the
                            # output-savings ledger reads a shaping label as
                            # "this outcome's output was shaped", so a label
                            # must not repeat on later turns. A usage-less
                            # turn's labels are dropped, not carried: they
                            # describe an output nobody measured, and the next
                            # turn's own labels describe its output.
                            turn_tags = ws_tags
                            turn_transforms: tuple[str, ...] = ()
                            if booking:
                                # What an extension recorded on this socket's scope
                                # (record_scope_savings) since the last turn rides
                                # with the frame this record books.
                                accumulate_savings(
                                    booking.rows,
                                    drain_scope_savings(getattr(websocket, "scope", None)),
                                )
                                turn_tags = {**ws_tags, **booking.tool_tags}
                                if booking.rows:
                                    turn_tags[SAVINGS_ATTRIBUTION_TAG] = booking.rows
                            if input_delta > 0:
                                turn_transforms = tuple(
                                    label
                                    for label in transforms_applied
                                    if not (hidden and label.startswith("output_shaper:"))
                                )
                            transforms_applied.clear()
                            await self._record_request_outcome(
                                RequestOutcome(
                                    # Per-emission ids keep dashboard request-log keys unique.
                                    request_id=await self._next_request_id(),
                                    # PERF remains grouped under the stable WS
                                    # session id even though feed rows are unique.
                                    perf_request_id=request_id,
                                    provider="openai",
                                    model=model_for_metrics,
                                    original_tokens=max(0, input_delta) + max(0, saved_delta),
                                    optimized_tokens=max(0, input_delta),
                                    # Summed from OpenAI's own response.completed usage frames.
                                    provider_input_tokens=max(0, input_delta),
                                    output_tokens=max(0, output_delta),
                                    tokens_saved=max(0, saved_delta),
                                    attempted_input_tokens=max(0, attempted_delta),
                                    cache_read_tokens=max(0, cache_read_delta),
                                    cache_write_tokens=max(0, cache_write_delta),
                                    uncached_input_tokens=max(0, uncached_delta),
                                    cache_inferred=ws_cache_inferred,
                                    total_latency_ms=latency_ms,
                                    overhead_ms=overhead_delta_ms,
                                    ttfb_ms=ttfb_for_record_ms,
                                    pipeline_timing=dashboard_pipeline_timing,
                                    transforms_applied=turn_transforms,
                                    shaped_output_tokens=shaped_output,
                                    num_messages=len(
                                        body.get("messages") or body.get("input") or []
                                    )
                                    if isinstance(body, dict)
                                    else 0,
                                    tags=turn_tags,
                                    conversation_key=booking_key,
                                    conversation_tokens_saved=booking_total,
                                    conversation_baseline_tokens_saved=(
                                        booking.baseline if booking else None
                                    ),
                                    conversation_floor_tokens_saved=booking.floor if booking else 0,
                                    conversation_parts=tuple(booking.parts) if booking else (),
                                    client=client,
                                    project=ws_turn_project_key,
                                )
                            )

                            # The PERF line for this Codex turn is emitted once by
                            # the outcome funnel above (emit_request_outcome), using
                            # the same per-turn deltas — a second emit here duplicated
                            # every WS turn in `headroom perf` (double saved + requests).

                            ws_recorded_input_tokens_total = ws_input_tokens_total
                            ws_recorded_output_tokens_total = ws_output_tokens_total
                            ws_recorded_cache_read_tokens_total = ws_cache_read_tokens_total
                            ws_recorded_cache_write_tokens_total = ws_cache_write_tokens_total
                            ws_recorded_uncached_input_tokens_total = ws_uncached_input_tokens_total
                            ws_recorded_overhead_ms_total = _current_ws_overhead_ms()
                            ws_recorded_compression_timing_totals.update(
                                ws_compression_timing_totals
                            )
                            if ttfb_for_record_ms > 0:
                                ws_recorded_ttfb_ms = True

                        # The retry-loop variable is safe to close over here:
                        # ``_upstream_to_client`` is defined and awaited within
                        # a single iteration and never escapes.
                        _first_event_started_at = _upstream_first_event_started  # noqa: B023

                        try:
                            upstream_frame_index = 0
                            async for msg in upstream:
                                upstream_frame_index += 1
                                ws_upstream_frames_total += 1
                                if session_handle is not None:
                                    session_handle.mark_activity()
                                if (
                                    _first_event_started_at is not None
                                    and "upstream_first_event" not in stage_timer
                                ):
                                    if ws_ttfb_ms is None:
                                        ws_ttfb_ms = (
                                            time.perf_counter() - session_started_at
                                        ) * 1000.0
                                    stage_timer.record(
                                        "upstream_first_event",
                                        (time.perf_counter() - _first_event_started_at) * 1000.0,
                                    )
                                if isinstance(msg, bytes):
                                    ws_last_upstream_frame_type = "binary"
                                    capture_codex_wire_debug(
                                        "ws_upstream_binary_frame",
                                        request_id=request_id,
                                        session_id=session_id,
                                        transport="websocket",
                                        direction="upstream_to_headroom",
                                        url=upstream_url,
                                        metadata={
                                            "frame": upstream_frame_index,
                                            "byte_count": len(msg),
                                        },
                                    )
                                    await websocket.send_bytes(msg)
                                    continue
                                msg_str = msg if isinstance(msg, str) else str(msg)
                                _upstream_frame_body: Any = None
                                try:
                                    _upstream_frame_body = json.loads(msg_str)
                                except json.JSONDecodeError:
                                    _upstream_frame_body = None
                                capture_codex_wire_debug(
                                    "ws_upstream_text_frame",
                                    request_id=request_id,
                                    session_id=session_id,
                                    transport="websocket",
                                    direction="upstream_to_headroom",
                                    url=upstream_url,
                                    body=_upstream_frame_body,
                                    raw_text=None if _upstream_frame_body is not None else msg_str,
                                    metadata={"frame": upstream_frame_index},
                                )

                                # Parse event
                                try:
                                    event = json.loads(msg_str)
                                except (json.JSONDecodeError, TypeError):
                                    ws_last_upstream_frame_type = "non_json"
                                    await websocket.send_text(msg_str)
                                    continue

                                event_type = event.get("type", "")
                                ws_last_upstream_frame_type = str(event_type or "unknown")
                                logger.debug(
                                    "[%s] WS upstream frame session_id=%s frame=%d type=%s",
                                    request_id,
                                    session_id,
                                    upstream_frame_index,
                                    ws_last_upstream_frame_type,
                                )
                                if event_type == "response.output_item.done":
                                    _remember_ws_tool_call(event.get("item"))
                                response = event.get("response")
                                completed_response_model = (
                                    str(response.get("model") or "unknown")
                                    if isinstance(response, dict)
                                    else "unknown"
                                )

                                ended_image_turn = None
                                if event_type == "response.created":
                                    _ws_image_turn_started(event)
                                    response_started_ms = time.perf_counter() * 1000.0
                                    response_memory_generation = ws_memory_generation
                                    response_memory_user_id = memory_user_id
                                    response_memory_request_ctx = memory_request_ctx
                                    response_memory_tool_names = memory_tool_names
                                    response_input = list(current_response_input)
                                    response_template = dict(current_response_template)
                                if event_type in {
                                    "response.completed",
                                    "response.failed",
                                    "response.incomplete",
                                }:
                                    ended_image_turn = _ws_image_turn_ended(event)
                                    ws_memory_response_pending = False
                                elif event_type == "error":
                                    _ws_image_create_rejected(event)
                                (
                                    usage_input_tokens,
                                    usage_output_tokens,
                                    usage_cache_read_tokens,
                                    usage_cache_write_tokens,
                                    usage_uncached_tokens,
                                    usage_cache_inferred,
                                ) = _extract_responses_usage(event)
                                if usage_input_tokens or usage_output_tokens:
                                    ws_cache_inferred = usage_cache_inferred
                                    ws_input_tokens_total += usage_input_tokens
                                    ws_output_tokens_total += usage_output_tokens
                                    ws_cache_read_tokens_total += usage_cache_read_tokens
                                    ws_cache_write_tokens_total += usage_cache_write_tokens
                                    ws_uncached_input_tokens_total += usage_uncached_tokens
                                response_id = (
                                    str(response.get("id") or "") or None
                                    if isinstance(response, dict)
                                    else None
                                )
                                if event_type == "response.created":
                                    ws_measures.created(response_id, _ws_lane(event))
                                elif event_type in {
                                    "response.completed",
                                    "response.failed",
                                    "response.incomplete",
                                }:
                                    ws_measures.ended(
                                        response_id,
                                        completed=event_type == "response.completed"
                                        and usage_input_tokens > 0,
                                        lane=_ws_lane(event),
                                    )
                                elif event_type == "error":
                                    _ws_error = event.get("error")
                                    ws_measures.errored(
                                        response_id,
                                        _ws_lane(event),
                                        _ws_error.get("code")
                                        if isinstance(_ws_error, dict)
                                        else None,
                                    )

                                if event_type in {"response.failed", "response.incomplete"}:
                                    # No outcome is recorded for this turn, so
                                    # its labels would ride on the next turn's
                                    # outcome. Rows and tool-schema tags stay
                                    # pending: that request was sent, billed
                                    # usage lands with the next outcome. A
                                    # failed continuation ends its logical
                                    # turn, so hidden output is dropped too.
                                    transforms_applied.clear()
                                    hidden_output_tokens = 0
                                    if ended_image_turn is not None:
                                        settle_image_turn(ended_image_turn, None)
                                    for buffered_event in event_buffer:
                                        await websocket.send_text(buffered_event)
                                    _reset()
                                    await websocket.send_text(msg_str)
                                    continue

                                memory_enabled = bool(
                                    self.memory_handler
                                    and response_memory_user_id
                                    and response_memory_request_ctx
                                    and response_memory_generation == ws_memory_generation
                                    and not ws_memory_overlap
                                    and ws_turn_project_features_allowed
                                    and ws_memory_tools_allowed
                                )
                                if not memory_enabled:
                                    for buffered_event in event_buffer:
                                        await websocket.send_text(buffered_event)
                                    _reset()
                                    if event_type == "response.completed":
                                        response_completed_seen = True
                                        await _record_ws_response_metrics()
                                    await websocket.send_text(msg_str)
                                    continue

                                if event_type == "response.output_item.done":
                                    item = event.get("item", {})
                                    if isinstance(item, dict):
                                        response_output_items.append(item)
                                        if (
                                            item.get("type") == "function_call"
                                            and item.get("name") in response_memory_tool_names
                                        ):
                                            pending_fcs.append(item)

                                if not decided or suppress_response:
                                    event_buffer.append(msg_str)
                                if not decided:
                                    if event_type == "response.output_item.added":
                                        item = event.get("item", {})
                                        if (
                                            isinstance(item, dict)
                                            and item.get("type") == "function_call"
                                            and item.get("name") in response_memory_tool_names
                                        ):
                                            suppress_response = True
                                            decided = True
                                            logger.info(
                                                f"[{request_id}] WS Memory: Detected "
                                                f"{item.get('name')} — suppressing response"
                                            )
                                        elif not (
                                            isinstance(item, dict)
                                            and item.get("type") == "reasoning"
                                        ):
                                            decided = True
                                            for buf in event_buffer:
                                                await websocket.send_text(buf)
                                            event_buffer.clear()
                                            continue
                                    elif event_type == "response.completed":
                                        decided = True
                                        response_completed_seen = True
                                        await _record_ws_response_metrics()
                                        for buf in event_buffer:
                                            await websocket.send_text(buf)
                                        _reset()
                                        continue
                                    if not decided:
                                        continue

                                if not suppress_response:
                                    await websocket.send_text(msg_str)
                                    if event_type == "response.completed":
                                        response_completed_seen = True
                                        await _record_ws_response_metrics()
                                        _reset()
                                    continue

                                if event_type != "response.completed":
                                    continue

                                response_completed_seen = True
                                # Recording clears the turn's labels, but the
                                # continuation below re-sends the same shaped
                                # template, so its outcome carries them too.
                                turn_labels = list(transforms_applied)
                                await _record_ws_response_metrics(hidden=True)

                                logger.info(
                                    f"[{request_id}] WS Memory: Executing "
                                    f"{len(pending_fcs)} tool(s) transparently"
                                )

                                # Execute memory tool calls.
                                tool_outputs: list[dict[str, Any]] = []
                                for fc in pending_fcs:
                                    call_id = fc.get("call_id", fc.get("id", ""))
                                    fc_name = fc.get("name", "")
                                    args_str = fc.get("arguments") or "{}"
                                    try:
                                        fc_args = json.loads(args_str)
                                    except (json.JSONDecodeError, TypeError):
                                        fc_args = {}

                                    if not self.memory_handler.is_project_unresolved(
                                        response_memory_request_ctx
                                    ):
                                        await self.memory_handler._ensure_initialized()
                                    if response_memory_generation != ws_memory_generation:
                                        break
                                    result = await self.memory_handler._execute_memory_tool(
                                        fc_name,
                                        fc_args,
                                        response_memory_user_id,
                                        "openai",
                                        request_context=response_memory_request_ctx,
                                    )

                                    tool_outputs.append(
                                        {
                                            "type": "function_call_output",
                                            "call_id": call_id,
                                            "output": result,
                                        }
                                    )
                                    logger.info(
                                        f"[{request_id}] WS Memory: Executed "
                                        f"{fc_name} for user {response_memory_user_id}"
                                    )

                                if response_memory_generation != ws_memory_generation:
                                    # No continuation is sent: the turn ends here.
                                    hidden_output_tokens = 0
                                    for buffered_event in event_buffer:
                                        await websocket.send_text(buffered_event)
                                    _reset()
                                    continue

                                stateless_input = _responses_stateless_input_items(response_input)
                                stateless_output = _responses_stateless_output_items(
                                    response_output_items
                                )
                                current_response_input = [
                                    *stateless_input,
                                    *stateless_output,
                                    *tool_outputs,
                                ]
                                continuation_response = {
                                    **response_template,
                                    "input": current_response_input,
                                }
                                continuation_response.pop("previous_response_id", None)
                                cont: dict[str, Any] = {
                                    "type": "response.create",
                                    "response": continuation_response,
                                }
                                continuation_raw = _strip_codex_lite_metadata(json.dumps(cont))
                                ws_memory_response_pending = True
                                # Headroom's own frame
                                ws_measures.sent(_WsFrame(), _ws_create_lane(cont))
                                # The continuation runs on the hidden response's
                                # lane, so its terminal event must settle its own
                                # turn, not a later client turn. It stages
                                # nothing: the images went with the hidden outcome.
                                _stage_ws_images(cont, key=f"{request_id}:continuation")
                                await _send_upstream(
                                    _normalize_ws_response_create_for_upstream(continuation_raw)
                                )
                                _append_unique_transforms(transforms_applied, turn_labels)
                                logger.info(
                                    f"[{request_id}] WS Memory: Sent continuation "
                                    f"with {len(tool_outputs)} result(s)"
                                )
                                _reset()

                            # The upstream iterator exits normally on a clean close.
                            # Ignore the handshake started by the client relay's cleanup.
                            if not ws_client_disconnect_seen:
                                upstream_close_code = getattr(upstream, "close_code", None)
                        except asyncio.CancelledError:
                            raise
                        except Exception as relay_err:
                            if "WebSocketDisconnect" not in type(relay_err).__name__:
                                # Capture for the outer classifier
                                # so ``upstream_error`` can be
                                # distinguished from a clean
                                # upstream disconnect.
                                upstream_relay_error = relay_err
                                upstream_close_code = getattr(relay_err, "code", None) or getattr(
                                    getattr(relay_err, "rcvd", None), "code", None
                                )
                                _upstream_close_reason = (
                                    getattr(relay_err, "reason", None)
                                    or getattr(getattr(relay_err, "rcvd", None), "reason", None)
                                    or str(relay_err)
                                )
                                logger.warning(
                                    "[%s] WS upstream→client relay ended: %s code=%s reason=%s",
                                    request_id,
                                    type(relay_err).__name__,
                                    upstream_close_code,
                                    _upstream_close_reason,
                                )
                                if os.environ.get(
                                    "HEADROOM_OPENAI_WS_PROPAGATE_UPSTREAM_CLOSE", ""
                                ).strip().lower() in (
                                    "1",
                                    "true",
                                    "yes",
                                    "on",
                                ):
                                    _client_close_code = (
                                        int(upstream_close_code)
                                        if isinstance(upstream_close_code, int)
                                        and 1000 <= int(upstream_close_code) <= 4999
                                        else 1011
                                    )
                                    closing_client_from_upstream = True
                                    with contextlib.suppress(Exception):
                                        await websocket.close(
                                            code=_client_close_code,
                                            reason=str(_upstream_close_reason)[:120],
                                        )
                            else:
                                client_close_code = getattr(relay_err, "code", None)
                        finally:
                            closing_client_from_upstream = True
                            with contextlib.suppress(Exception):
                                await websocket.close()

                    # --- Unit 3: deterministic relay-task cancellation ---
                    # Spawn each half as a named task so we can:
                    #   (a) attach them to the session registry for
                    #       ``/debug/ws-sessions``,
                    #   (b) cancel the survivor explicitly when the
                    #       first one exits, and
                    #   (c) classify the termination cause for the
                    #       duration histogram.
                    client_task = asyncio.create_task(
                        _client_to_upstream(),
                        name=f"codex-ws-c2u-{session_id}",
                    )
                    upstream_task = asyncio.create_task(
                        _upstream_to_client(),
                        name=f"codex-ws-u2c-{session_id}",
                    )
                    relay_tasks = [client_task, upstream_task]
                    if ws_sessions is not None:
                        ws_sessions.attach_tasks(session_id, relay_tasks)
                        metrics_for_tasks = getattr(self, "metrics", None)
                        if metrics_for_tasks is not None and hasattr(
                            metrics_for_tasks, "inc_active_relay_tasks"
                        ):
                            try:
                                metrics_for_tasks.inc_active_relay_tasks(len(relay_tasks))
                            except Exception:  # pragma: no cover - defensive
                                pass

                    try:
                        done, pending = await asyncio.wait(
                            {client_task, upstream_task},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        # Cancel the survivor so we don't leak the
                        # partner task. Suppress the CancelledError
                        # we just raised ourselves — any *other*
                        # exception from the cancelled task is
                        # already logged inside its own try/except.
                        for t in pending:
                            t.cancel()
                        if pending:
                            with contextlib.suppress(asyncio.CancelledError):
                                await asyncio.gather(*pending, return_exceptions=True)

                        # Classify termination cause from whichever
                        # task completed first. ``CancelledError``
                        # can show up on the "done" side if the
                        # handler itself was cancelled from outside
                        # (e.g. server shutdown).
                        for t in done:
                            exc = None
                            # Cancelled tasks raise CancelledError from
                            # .exception(); surface it explicitly so the
                            # downstream ``isinstance(exc, CancelledError)``
                            # branches actually run. For any other
                            # unexpected state (``InvalidStateError`` if
                            # the task somehow isn't done — shouldn't
                            # happen post-gather but defensive), we
                            # suppress and leave ``exc`` as ``None``.
                            if t.cancelled():
                                exc = asyncio.CancelledError()
                            else:
                                with contextlib.suppress(asyncio.InvalidStateError):
                                    exc = t.exception()
                            task_name = t.get_name() or ""
                            if t is client_task:
                                if termination_cause == "budget_exceeded":
                                    pass
                                elif client_relay_error is not None:
                                    termination_cause = "client_error"
                                elif exc is None:
                                    termination_cause = "client_disconnect"
                                elif isinstance(exc, asyncio.CancelledError):
                                    termination_cause = "client_disconnect"
                                else:
                                    # Distinguish legitimate client
                                    # disconnect exceptions from
                                    # real errors: WebSocketDisconnect
                                    # is a normal client exit.
                                    if "WebSocketDisconnect" in type(exc).__name__:
                                        termination_cause = "client_disconnect"
                                    else:
                                        termination_cause = "client_error"
                            elif t is upstream_task:
                                if upstream_relay_error is not None:
                                    termination_cause = "upstream_error"
                                    logger.debug(
                                        f"[{request_id}] WS relay {task_name} "
                                        f"raised: {upstream_relay_error!r}"
                                    )
                                elif exc is None:
                                    termination_cause = (
                                        "response_completed"
                                        if response_completed_seen
                                        else "upstream_disconnect"
                                    )
                                elif isinstance(exc, asyncio.CancelledError):
                                    termination_cause = "upstream_disconnect"
                                else:
                                    termination_cause = "upstream_error"
                                    logger.debug(
                                        f"[{request_id}] WS relay {task_name} raised: {exc!r}"
                                    )
                        if (
                            ws_cancel_frames > 0
                            and not response_completed_seen
                            and termination_cause
                            in {"upstream_disconnect", "client_disconnect", "unknown"}
                        ):
                            termination_cause = "client_cancel"
                    finally:
                        # In case anything above raised before the
                        # cancel-and-await loop ran.
                        for t in relay_tasks:
                            if not t.done():
                                t.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await asyncio.gather(*relay_tasks, return_exceptions=True)

                    logger.info(
                        "[%s] WS /v1/responses completed "
                        "(tokens_saved=%d, cause=%s, client_frames=%d, upstream_frames=%d, "
                        "cancel_frames=%d, client_disconnect=%s, last_client_type=%s, "
                        "last_upstream_type=%s)",
                        request_id,
                        tokens_saved,
                        termination_cause,
                        ws_client_frames_total,
                        ws_upstream_frames_total,
                        ws_cancel_frames,
                        ws_client_disconnect_seen,
                        ws_last_client_frame_type,
                        ws_last_upstream_frame_type,
                    )
            else:
                cost_tracker = self.cost_tracker
                if cost_tracker:
                    allowed, _ = cost_tracker.check_budget()
                    if not allowed:
                        logger.warning(
                            "event=websocket_budget_exceeded request_id=%s session_id=%s fallback=1",
                            request_id,
                            session_id,
                        )
                        termination_cause = "budget_exceeded"
                        with contextlib.suppress(Exception):
                            await websocket.close(
                                code=1008,
                                reason=cost_tracker.budget_denial_detail()[:120],
                            )
                        return
                # WS upgrade failed (HTTP 500 from OpenAI is common).
                # Fall back to HTTP POST streaming and relay SSE events
                # back over the client WebSocket transparently.
                ws_err = ws_last_err or RuntimeError("unknown websocket connect failure")
                _ws_detail = str(ws_err)
                if hasattr(ws_err, "response"):
                    resp_body = getattr(getattr(ws_err, "response", None), "body", b"")
                    if resp_body:
                        from headroom.proxy.helpers import safe_decode_for_logging

                        _ws_detail += " | " + upstream_text_for_log(
                            safe_decode_for_logging(resp_body, max_bytes=300)
                        )
                logger.warning(
                    f"[{request_id}] WS upstream failed ({_ws_detail}), "
                    f"falling back to HTTP POST streaming"
                )
                # Logs the certificate issuer + fix once per host when the
                # failure is an untrusted TLS-inspection root.
                from headroom.proxy.tls_diagnostics import describe_upstream_failure_async

                await describe_upstream_failure_async(ws_err, upstream_url)
                fallback_kwargs: dict[str, Any] = {}
                if custom_upstream_base_url is not None:
                    fallback_kwargs["http_url_override"] = re.sub(
                        r"^ws(s?)://", r"http\1://", upstream_url
                    )
                (
                    fb_input_tokens,
                    fb_output_tokens,
                    fb_cache_read_tokens,
                    fb_cache_write_tokens,
                    fb_uncached_tokens,
                    ws_cache_inferred,
                ) = await self._ws_http_fallback(
                    websocket,
                    body,
                    first_msg_raw,
                    upstream_headers,
                    request_id,
                    **fallback_kwargs,
                )
                # Fold the fallback's provider usage into the session totals so
                # the WS session-end outcome records the authoritative wire-token
                # count instead of 0 (#2957).
                ws_input_tokens_total += fb_input_tokens
                ws_output_tokens_total += fb_output_tokens
                ws_cache_read_tokens_total += fb_cache_read_tokens
                ws_cache_write_tokens_total += fb_cache_write_tokens
                ws_uncached_input_tokens_total += fb_uncached_tokens

            # ── WS session-end metric + RequestLog ──────────────────
            #
            # Unconditional (was previously gated on `tokens_saved>0`,
            # which made first-frame no-changes invisible). We record
            # one entry per WS session that aggregates `tokens_saved`
            # across every `response.create` frame compressed by the
            # first-frame block + `_maybe_compress_response_create_frame`.
            # The RequestLog entry mirrors the streaming.py /
            # anthropic.py shape so /transformations/feed surfaces
            # Codex WS turns.
            ws_session_duration_ms = (time.perf_counter() - session_started_at) * 1000.0
            ws_inner_for_telemetry: dict[str, Any] = (
                body.get("response", body) if isinstance(body, dict) else {}
            )
            if not isinstance(ws_inner_for_telemetry, dict):
                ws_inner_for_telemetry = {}
            model_name = str(current_response_template.get("model") or "unknown")
            _final_auth_mode = classify_auth_mode(ws_headers)
            residual_input_tokens = max(0, ws_input_tokens_total - ws_recorded_input_tokens_total)
            residual_output_tokens = max(
                0, ws_output_tokens_total - ws_recorded_output_tokens_total
            )
            residual_cache_read_tokens = max(
                0, ws_cache_read_tokens_total - ws_recorded_cache_read_tokens_total
            )
            residual_cache_write_tokens = max(
                0, ws_cache_write_tokens_total - ws_recorded_cache_write_tokens_total
            )
            residual_uncached_input_tokens = max(
                0,
                ws_uncached_input_tokens_total - ws_recorded_uncached_input_tokens_total,
            )
            # Savings no per-turn record booked: frames still outstanding,
            # frames deferred after the last completion with usage, and
            # compression of a frame never sent over the socket (the HTTP
            # fallback's). With no residual input there is no spend to pair them
            # with: drop them rather than write a savings-with-zero-spend
            # checkpoint.
            # Scope savings no turn drained are the session's.
            accumulate_savings(
                ws_turn_savings, drain_scope_savings(getattr(websocket, "scope", None))
            )
            unbooked = ws_measures.close()
            unbooked.absorb(_ws_frame())
            residual_tokens_saved = _deferrable_savings_delta(
                residual_input_tokens, max(0, unbooked.saved)
            )
            residual_attempted_input_tokens = max(0, unbooked.attempted)
            (
                final_overhead_delta_ms,
                final_ttfb_ms,
                final_pipeline_timing,
            ) = _prepare_ws_performance_metrics()
            ws_session_tags = {
                **(ws_tags or {}),
                "auth_mode": _final_auth_mode.value,
                "endpoint": "responses_ws",
                "compression_scope": "live_zone",
                "cache_policy": "prefix_safe",
                "transport": "websocket",
                "route": "chatgpt_subscription" if is_chatgpt_auth else "openai_api",
                "ws_response_create_frames": str(ws_response_create_frames),
                "ws_frames_compressed": str(ws_frames_compressed),
                "ws_client_frames_total": str(ws_client_frames_total),
                "ws_upstream_frames_total": str(ws_upstream_frames_total),
                "ws_cancel_frames": str(ws_cancel_frames),
                "ws_last_client_frame_type": ws_last_client_frame_type,
                "ws_last_upstream_frame_type": ws_last_upstream_frame_type,
                "ws_client_disconnect_seen": str(ws_client_disconnect_seen),
                "ws_termination_cause": termination_cause,
                "cache_read_tokens": str(ws_cache_read_tokens_total),
                "cache_write_tokens": str(ws_cache_write_tokens_total),
                "uncached_input_tokens": str(ws_uncached_input_tokens_total),
            }
            # Rows, tool-schema tags and labels no per-turn record claimed ride
            # with the residual, under the same input-usage gate as
            # ``residual_tokens_saved``.
            if residual_input_tokens > 0:
                ws_session_tags.update(unbooked.tool_tags)
                if unbooked.rows:
                    ws_session_tags[SAVINGS_ATTRIBUTION_TAG] = unbooked.rows
            if (
                residual_input_tokens > 0
                or residual_output_tokens > 0
                or residual_tokens_saved > 0
                or residual_cache_read_tokens > 0
                or residual_cache_write_tokens > 0
                or residual_uncached_input_tokens > 0
                or residual_attempted_input_tokens > 0
                or final_overhead_delta_ms > 0
                or final_ttfb_ms > 0
            ):
                # Session-end residual: tokens not captured by any
                # per-turn record (e.g. signaling frames after the
                # last response.completed). The funnel emits the full
                # bookkeeping quartet for the residual. This is the
                # session's ONLY end-of-session RequestLog row: per-turn
                # rows already carry the session's tokens as deltas, so a
                # separate cumulative session-summary row would double-count
                # Codex WS traffic in the recent-requests feed and every
                # log-derived stat (savings, throughput).
                from headroom.proxy.helpers import compute_turn_id

                ws_messages_for_log: list[dict[str, Any]] = []
                ws_input_for_log = ws_inner_for_telemetry.get("input")
                ws_instructions_for_log = ws_inner_for_telemetry.get("instructions")
                if isinstance(ws_instructions_for_log, str) and ws_instructions_for_log:
                    ws_messages_for_log.append(
                        {"role": "system", "content": ws_instructions_for_log}
                    )
                if isinstance(ws_input_for_log, str) and ws_input_for_log:
                    ws_messages_for_log.append({"role": "user", "content": ws_input_for_log})
                await self._record_request_outcome(
                    RequestOutcome(
                        # Per-emission ids keep dashboard request-log keys unique.
                        request_id=await self._next_request_id(),
                        perf_request_id=request_id,
                        provider="openai",
                        model=model_name,
                        original_tokens=residual_input_tokens + residual_tokens_saved,
                        optimized_tokens=residual_input_tokens,
                        # Summed from OpenAI's own response.completed usage frames.
                        provider_input_tokens=residual_input_tokens,
                        output_tokens=residual_output_tokens,
                        tokens_saved=residual_tokens_saved,
                        attempted_input_tokens=residual_attempted_input_tokens,
                        cache_read_tokens=residual_cache_read_tokens,
                        cache_write_tokens=residual_cache_write_tokens,
                        uncached_input_tokens=residual_uncached_input_tokens,
                        cache_inferred=ws_cache_inferred,
                        total_latency_ms=ws_session_duration_ms,
                        overhead_ms=final_overhead_delta_ms,
                        ttfb_ms=final_ttfb_ms,
                        pipeline_timing=final_pipeline_timing,
                        transforms_applied=tuple(transforms_applied)
                        if residual_input_tokens > 0
                        else (),
                        tags=ws_session_tags,
                        # Without input usage the residual books no savings
                        # (above), so it must not move the conversation's
                        # baseline either: the key and total ride only with
                        # usage, as the HTTP fallback's do.
                        conversation_key=ws_conversation_key if residual_input_tokens > 0 else None,
                        conversation_tokens_saved=(
                            ws_conversation_tokens_saved if residual_input_tokens > 0 else None
                        ),
                        client=client,
                        project=ws_turn_project_key,
                        request_messages=ws_messages_for_log
                        if getattr(self.config, "log_full_messages", False)
                        else None,
                        turn_id=compute_turn_id(
                            model_name,
                            ws_instructions_for_log,
                            ws_messages_for_log,
                        ),
                    )
                )
                ws_recorded_overhead_ms_total = _current_ws_overhead_ms()
                if final_ttfb_ms > 0:
                    ws_recorded_ttfb_ms = True

        except Exception as e:
            if "WebSocketDisconnect" in type(e).__name__:
                client_close_code = getattr(e, "code", None)
                # Unit 3: client dropped the socket before or during
                # relay. The registry classifier may already have set
                # ``client_disconnect`` via the relay task exit path;
                # preserve that, otherwise set it here.
                if termination_cause == "unknown":
                    termination_cause = "client_disconnect"
            else:
                # Extract response body from websockets InvalidStatus for better debugging
                error_detail = str(e)
                if hasattr(e, "response"):
                    try:
                        resp = e.response
                        body_bytes = getattr(resp, "body", None) or b""
                        if body_bytes:
                            from headroom.proxy.helpers import safe_decode_for_logging

                            error_detail += " | body: " + upstream_text_for_log(
                                safe_decode_for_logging(body_bytes, max_bytes=500)
                            )
                    except Exception:
                        pass
                logger.error(f"[{request_id}] WS proxy error: {error_detail}")
                if termination_cause == "unknown":
                    termination_cause = "client_error"
            with contextlib.suppress(Exception):
                await websocket.close(code=1011, reason=str(e)[:120])
        finally:
            # Drain any background loser-dial cleanup started by the pinned
            # address race. Cancellation fallback is handled in the race's own
            # finally, so this is the winner path's teardown.
            for _cleanup_task in ws_race_cleanup_tasks:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await _cleanup_task
            # Unit 2: emit structured per-session stage timings.
            stage_timer.record(
                "total_session",
                (time.perf_counter() - session_started_at) * 1000.0,
            )
            # Close the upstream WS on early-return paths (e.g. first-frame
            # timeout after we connected). The relay path closes it via
            # `async with upstream`; this idempotent backstop covers the rest.
            with contextlib.suppress(Exception):
                if upstream is not None:
                    await upstream.close()
            # Unit 3: deregister the session before (or independently
            # of) the stage-timings log so a failure there cannot leak
            # the registry entry. ``deregister`` is idempotent, so a
            # session that never registered is a no-op.
            if ws_sessions is not None and session_handle is not None:
                # Use deregister_and_count so the handle pop and the
                # relay-task count are read atomically inside the
                # registry. Capturing ``len(session_handle.relay_tasks)``
                # separately before ``deregister`` would risk drift if
                # the registry's bookkeeping ever changes.
                _deregistered, released_tasks = ws_sessions.deregister_and_count(
                    session_id, cause=termination_cause
                )
                session_duration_ms = (time.perf_counter() - session_started_at) * 1000.0
                metrics_for_close = getattr(self, "metrics", None)
                if metrics_for_close is not None:
                    with contextlib.suppress(Exception):
                        if hasattr(metrics_for_close, "dec_active_ws_sessions"):
                            metrics_for_close.dec_active_ws_sessions()
                        if released_tasks and hasattr(metrics_for_close, "dec_active_relay_tasks"):
                            metrics_for_close.dec_active_relay_tasks(released_tasks)
                        if hasattr(metrics_for_close, "record_ws_session_duration"):
                            metrics_for_close.record_ws_session_duration(
                                session_duration_ms, termination_cause
                            )
            metrics_for_ws_inbound_close = getattr(self, "metrics", None)
            if metrics_for_ws_inbound_close is not None and hasattr(
                metrics_for_ws_inbound_close, "record_inbound_response"
            ):
                with contextlib.suppress(Exception):
                    metrics_for_ws_inbound_close.record_inbound_response(
                        status_code=f"ws:{termination_cause}"
                    )
            logger.info(
                "event=proxy_inbound_websocket_closed request_id=%s session_id=%s "
                "path=%s cause=%s duration_ms=%.2f client_close_code=%s upstream_close_code=%s",
                request_id,
                session_id,
                _ws_path,
                termination_cause,
                (time.perf_counter() - session_started_at) * 1000.0,
                client_close_code,
                upstream_close_code,
            )
            await emit_stage_timings_log(
                path="openai_responses_ws",
                request_id=request_id,
                session_id=session_id,
                stage_timer=stage_timer,
                expected_stages=(
                    "accept",
                    "first_client_frame",
                    "upstream_connect",
                    "upstream_first_event",
                    "memory_context",
                    "compression",
                    "total_session",
                ),
                metrics=getattr(self, "metrics", None),
            )

    def _ws_http_fallback_timeout(self) -> httpx.Timeout:
        """Timeout for the WS->HTTP fallback POST.

        This used to be a bare ``timeout=120.0``. httpx expands a float across
        all four phases, so connecting and pooling silently got 120s instead of
        the configured 10s, and the send ignored ``write_timeout_seconds``
        entirely — an operator tightening either knob had no effect on this
        path. Only ``read`` was ever meant to be 120s here (#3259 follow-up).
        """
        return httpx.Timeout(
            connect=self.config.connect_timeout_seconds,
            read=_WS_HTTP_FALLBACK_READ_TIMEOUT_SECONDS,
            write=self.config.write_timeout_seconds,
            pool=self.config.connect_timeout_seconds,
        )

    async def _ws_http_fallback(
        self,
        websocket: WebSocket,
        body: dict[str, Any],
        first_msg_raw: str,
        upstream_headers: dict[str, str],
        request_id: str,
        *,
        http_url_override: str | None = None,
    ) -> tuple[int, int, int, int, int, bool]:
        """Fall back to HTTP POST streaming when upstream WS fails.

        Converts the WS ``response.create`` message to an HTTP POST to
        ``/v1/responses?stream=true``, reads SSE events, and relays each
        ``data:`` line as a WS text message to the client.  This makes
        Codex work immediately instead of exhausting its WS retry budget.

        Returns ``(input, output, cache_read, cache_write, uncached)`` provider
        usage parsed from the ``response.completed`` SSE event. The caller folds
        it into the session totals so the WS session-end outcome uses the
        authoritative wire-token count; otherwise a fallback recorded
        ``input_tokens=0`` and savings percentages blew past 100 (#2957).
        """
        # Five summed counters, then whether the latest frame's write was
        # inferred (see _openai_responses_cache_split).
        fallback_usage: list[int] = [0, 0, 0, 0, 0, True]

        def _accumulate_usage(data_str: str) -> None:
            try:
                event = json.loads(data_str)
            except (json.JSONDecodeError, TypeError):
                return
            if isinstance(event, dict) and event.get("type") == "response.completed":
                usage = _extract_responses_usage(event)
                for i, value in enumerate(usage[:5]):
                    fallback_usage[i] += value
                fallback_usage[5] = usage[5]

        # Route to correct endpoint based on auth mode
        is_chatgpt_fallback = has_chatgpt_account_header(upstream_headers)
        if is_chatgpt_fallback:
            http_url = codex_responses_http_url()
        elif http_url_override is not None:
            http_url = http_url_override
        else:
            http_url = build_copilot_upstream_url(self.OPENAI_API_URL, "/v1/responses")

        # Build HTTP body from the WS response.create payload.
        # WS messages use {"type": "response.create", "response": {...}} wrapper.
        # The HTTP POST endpoint expects the inner response object directly.
        http_body: dict[str, Any]
        try:
            parsed = json.loads(first_msg_raw) if isinstance(first_msg_raw, str) else body
        except (json.JSONDecodeError, TypeError):
            parsed = body

        # Normalize WebSocket response.create payload into the HTTP request body.
        # Codex may send either:
        # 1. {"type":"response.create","response":{...}}
        # 2. {"type":"response.create", ...response fields...}
        if isinstance(parsed, dict) and isinstance(parsed.get("response"), dict):
            http_body = dict(parsed["response"])
        elif isinstance(parsed, dict):
            http_body = dict(parsed)
            if http_body.get("type") == "response.create":
                http_body.pop("type", None)
        else:
            http_body = body if isinstance(body, dict) else {}

        # Some clients include response-ish metadata that the HTTP endpoint rejects.
        if http_body.get("type") in {"response.create", "response"}:
            http_body.pop("type", None)

        # Ensure streaming is enabled so we get SSE events
        http_body["stream"] = True
        mutation_reasons = ["ws_http_fallback_resynthesized"]
        if _ensure_chatgpt_responses_store_false(
            http_body,
            is_chatgpt_auth=is_chatgpt_fallback,
        ):
            mutation_reasons.append("chatgpt_store_false")

        # Build HTTP headers from the upstream headers (already stripped of WS
        # hop-by-hop headers by the caller).
        http_headers = dict(upstream_headers)
        http_headers["content-type"] = "application/json"

        # Byte-faithful re-serialization (PR-A3, fixes P0-2). The WS payload
        # is always synthesized from the WebSocket frame so the body is
        # treated as mutated; we still go through the canonical path so
        # numeric precision and UTF-8 are preserved.
        from headroom.proxy.body_forwarding import prepare_outbound_body_bytes
        from headroom.proxy.helpers import log_outbound_request

        outbound_bytes, outbound_source = prepare_outbound_body_bytes(
            body=http_body,
            original_body_bytes=None,
            body_mutated=True,
        )
        log_outbound_request(
            forwarder="openai_ws",
            method="POST",
            path=http_url,
            body_bytes_count=len(outbound_bytes),
            body_mutated=True,
            mutation_reasons=mutation_reasons,
            request_id=request_id,
            source=outbound_source,
        )

        logger.debug(f"[{request_id}] WS→HTTP fallback POST to {http_url}")

        try:
            retry_attempts = max(1, getattr(self.config, "retry_max_attempts", 3))
            for http_attempt in range(retry_attempts):
                try:
                    async with self.http_client.stream(
                        "POST",
                        http_url,
                        headers=http_headers,
                        content=outbound_bytes,
                        timeout=self._ws_http_fallback_timeout(),
                    ) as response:
                        if response.status_code != 200:
                            error_body = b""
                            async for chunk in response.aiter_bytes():
                                error_body += chunk
                                if len(error_body) > 2000:
                                    break
                            from headroom.proxy.helpers import safe_decode_for_logging

                            error_text = safe_decode_for_logging(error_body)
                            logger.error(
                                f"[{request_id}] WS→HTTP fallback got {response.status_code}: "
                                f"{upstream_text_for_log(error_text[:500])}"
                            )
                            # Send error as WS message so client sees it
                            error_event = {
                                "type": "error",
                                "error": {
                                    "type": "server_error",
                                    "message": f"Upstream returned {response.status_code}",
                                },
                            }
                            await websocket.send_text(json.dumps(error_event))
                            return tuple(fallback_usage)  # type: ignore[return-value]

                        # Refresh Codex /stats from the fallback response
                        # headers. We can't forward them onto the client 101
                        # (already accepted headerless on this arm), but /stats
                        # parity is still worth keeping on a WS->HTTP fallback.
                        with contextlib.suppress(Exception):
                            from headroom.subscription.codex_rate_limits import (
                                get_codex_rate_limit_state,
                            )

                            get_codex_rate_limit_state().update_from_headers(dict(response.headers))

                        # Relay SSE events as WS text messages
                        buffer = ""
                        async for chunk in response.aiter_text():
                            buffer += chunk
                            while "\n" in buffer:
                                line, buffer = buffer.split("\n", 1)
                                line = line.strip()
                                if not line:
                                    continue
                                if line.startswith("data: "):
                                    data = line[6:]
                                    if data == "[DONE]":
                                        continue
                                    _accumulate_usage(data)
                                    try:
                                        await websocket.send_text(data)
                                    except Exception:
                                        return tuple(fallback_usage)  # type: ignore[return-value]
                                elif line.startswith("event: "):
                                    # SSE event type — skip, the data line contains the type
                                    continue

                        # Flush any remaining data in buffer
                        for line in buffer.strip().splitlines():
                            line = line.strip()
                            if line.startswith("data: ") and line[6:] != "[DONE]":
                                _accumulate_usage(line[6:])
                                with contextlib.suppress(Exception):
                                    await websocket.send_text(line[6:])
                        return tuple(fallback_usage)  # type: ignore[return-value]
                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as http_err:
                    if http_attempt >= retry_attempts - 1:
                        raise

                    delay_with_jitter = jitter_delay_ms(
                        self.config.retry_base_delay_ms,
                        self.config.retry_max_delay_ms,
                        http_attempt,
                    )
                    logger.warning(
                        f"[{request_id}] WS→HTTP fallback connect failed "
                        f"(attempt {http_attempt + 1}/{retry_attempts}): {http_err}; "
                        f"retrying in {delay_with_jitter:.0f}ms"
                    )
                    await asyncio.sleep(delay_with_jitter / 1000)

        except Exception as http_err:
            logger.error(f"[{request_id}] WS→HTTP fallback failed: {http_err}")
            error_event = {
                "type": "error",
                "error": {
                    "type": "server_error",
                    "message": f"HTTP fallback failed: {http_err!s}"[:200],
                },
            }
            with contextlib.suppress(Exception):
                await websocket.send_text(json.dumps(error_event))
        finally:
            with contextlib.suppress(Exception):
                await websocket.close()
        return tuple(fallback_usage)  # type: ignore[return-value]

    def _derived_compress_pipeline(
        self, key: str, *, gateway_kompress: bool | None = None, **overrides: Any
    ) -> Any:
        """Cached ``/v1/compress`` pipeline derived from the live OpenAI router.

        In-request Kompress is off here unless ``HEADROOM_GATEWAY_KOMPRESS=1``
        (or ``gateway_kompress=True``, for a mode whose whole point is Kompress).
        With the env unset, an explicit Kompress choice (``compressors``
        naming ``kompress``, or ``force_kompress_all``) keeps it on; an explicit
        ``HEADROOM_GATEWAY_KOMPRESS=0`` turns it off regardless.
        On the gateway path it cost seconds per call on a CPU sidecar (~10 ms a
        word, up to 14 s on one request) for about 0.3% of the tokens saved;
        tool-description condensing, which also uses the model, runs at startup
        or from stored answers and is not affected. It still respects the
        operator's own switches: it never turns Kompress back on where
        ``HEADROOM_DISABLE_KOMPRESS*`` turned it off.

        ``overrides`` are applied to the live ContentRouter's config, so the
        derived pipeline inherits every operator setting (Kompress on/off,
        exclusions, profile knobs) and differs only in what the caller needs.

        The derived router deliberately does NOT share the base router's
        compression cache. ``ContentRouter._cache`` is per-instance, and its
        keys do not encode the CCR-marker mode, so a shared cache would serve
        marker-laden entries (written by the OpenAI request path) to this
        marker-free path and vice versa. Sharing would be a correctness bug,
        not an optimisation — the duplicate cache is the intended trade.

        Built with ``provider=None`` on purpose: ``TransformPipeline`` then
        resolves the tokenizer from the per-model registry
        (``headroom.tokenizers.get_tokenizer``) on every call instead of pinning
        one provider's counter for the whole route.

        That matters because this route does no format conversion — callers send
        whichever wire shape they already use. The provider counters walk only the
        block types they own (``OpenAITokenCounter`` handles ``text`` and
        ``image_url``; everything else falls through with NO else branch, so an
        Anthropic ``tool_result`` contributed literally zero and ``tokens_saved``
        reported 0 on requests where compression really ran). Every registry
        tokenizer derives from ``BaseTokenizer``, whose ``_count_content_parts``
        ends in a serialize-and-count catch-all, so no block type counts as zero
        and there is no per-provider type list to keep in sync. It also stops
        defaulting Gemini/Mistral/DeepSeek/Kimi traffic to a tiktoken count when
        the registry already has a calibrated counter for them.

        Note the pipeline's own ``_provider_name()`` is therefore ``None`` here.
        That is honest for a provider-agnostic route — it used to report
        ``"openai"`` even for Claude payloads — and the request outcome still
        records ``provider="compress"`` for /stats and /metrics.

        ponytail: a first-request race just builds it twice — both are
        equivalent and Kompress weights are cached at module level, so no lock.
        """
        cache = getattr(self, "_compress_pipeline_cache", None)
        if cache is None:
            cache = self._compress_pipeline_cache = {}
        cached = cache.get(key)
        if cached is not None:
            return cached

        from headroom.transforms.compression_units import find_content_router
        from headroom.transforms.content_router import ContentRouter
        from headroom.transforms.pipeline import TransformPipeline

        base = find_content_router(self.openai_pipeline)
        if base is None:  # ponytail: nothing to derive from — use default pipeline
            return self.openai_pipeline
        if gateway_kompress is None:
            gateway_kompress = gateway_kompress_setting()
        if gateway_kompress is None:
            # Unset: an operator who chose Kompress by name (`--compressor
            # kompress`, or forced all text through it) keeps it here too.
            gateway_kompress = bool(
                "kompress" in (getattr(self.config, "compressors", None) or ())
                or getattr(self.config, "force_kompress_all", False)
            )
        if not gateway_kompress:
            overrides["enable_kompress"] = False
        pipeline = TransformPipeline(
            transforms=[ContentRouter(replace(base.config, **overrides), observer=self.metrics)],
            provider=None,  # per-model registry tokenizer — see docstring
        )
        cache[key] = pipeline
        return pipeline

    def _no_ccr_pipeline(self) -> Any:
        """Default ``/v1/compress`` pipeline: compress, but emit no CCR markers.

        Every caller of this route is a gateway/sidecar or SDK client that
        forwards the returned messages straight to a provider. A
        ``Retrieve more: hash=`` marker is only useful to a caller that also
        injects the ``headroom_retrieve`` tool AND can reach ``/v1/retrieve``
        (loopback-only). LiteLLM's `headroom` guardrail — the main consumer —
        does neither: it swaps ``messages`` and forwards. So markers here are a
        dangling pointer for the model plus a pointless CCR store write.
        ``config.mode="ccr"`` opts back in for callers that do run the loop
        (e.g. the TypeScript SDK's ``retrieve``/``handleToolCall``).

        Nothing else changes: same compressors, same aggressiveness. Measured
        identical token savings to the marker-on default on OpenAI-shaped
        gateway traffic.
        """
        return self._derived_compress_pipeline(
            "no_ccr",
            ccr_inject_marker=False,  # no markers in returned content
            ccr_enabled=False,  # no CCR store writes
        )

    def _ccr_pipeline(self) -> Any:
        """Pipeline for ``/v1/compress`` ``config.mode="ccr"``.

        No config overrides: markers and CCR store writes are exactly what this
        mode asks for, so it inherits the live router's settings verbatim. It is
        still a DERIVED pipeline rather than ``openai_pipeline`` so the tokenizer
        comes from the per-model registry instead of a pinned provider counter.
        """
        return self._derived_compress_pipeline("ccr")

    def _lossy_inline_pipeline(self) -> Any:
        """Pipeline for ``/v1/compress`` ``config.mode="lossy_inline"``.

        Runs the lossless byte/data fold first, then Kompresses the folded
        remainder (``lossless_then_lossy``), marker-free like
        :meth:`_no_ccr_pipeline`. Kept as a distinct mode because the
        fold-then-Kompress ordering is a different compression posture, not a
        different CCR setting. The one ``/v1/compress`` mode that runs Kompress
        without ``HEADROOM_GATEWAY_KOMPRESS``: the request names it.
        """
        return self._derived_compress_pipeline(
            "lossy_inline",
            gateway_kompress=True,  # the caller asked for Kompress by name
            lossless=False,  # lossy mode (not lossless-only)
            lossless_then_lossy=True,  # fold first, then Kompress the remainder
            ccr_inject_marker=False,  # inline, marker-free everywhere
            ccr_enabled=False,  # no CCR store writes
            smart_crusher_lossless_only=False,  # keep SmartCrusher lossy
        )

    def _lossless_pipeline(self) -> Any:
        """Pipeline for ``/v1/compress`` ``config.mode="lossless"``.

        The per-request form of the proxy's ``--lossless``: format-native folds
        only, with no markers and no CCR store, so a sidecar with no retrieval
        loop loses nothing. A registered lossless provider still competes.
        ``handle_compress`` also turns off cross-turn dedup pointers, which a
        client that never numbers its messages cannot resolve.
        """
        return self._derived_compress_pipeline(
            "lossless",
            lossless=True,
            smart_crusher_lossless_only=True,
            ccr_inject_marker=False,
            ccr_enabled=False,
            # Stale-Read pointers drop the file body and need the retrieval tool.
            read_lifecycle=ReadLifecycleConfig(enabled=False),
        )

    async def handle_compress(self, request: Request) -> JSONResponse:
        """Compress messages without calling an LLM.

        POST /v1/compress
        Body: {"messages": [...], "model": "...", "config": {}}

        ``config.mode`` selects the pipeline:

        * unset (default) — marker-free; forward the result straight to a
          provider with no CCR retrieval round-trip (see _no_ccr_pipeline).
        * ``"ccr"`` — CCR markers + store writes, for a caller that injects the
          ``headroom_retrieve`` tool and can reach loopback ``/v1/retrieve``.
        * ``"lossy_inline"`` (alias ``"lossless_then_lossy"``) — marker-free,
          lossless fold first then Kompress the remainder.
        * ``"lossless"`` — marker-free, lossless folds only. This covers message
          compression; on a gateway turn, tool schema compaction and registered
          turn hooks still run as configured.

        Any other ``config.mode`` value is a 400 (see ``COMPRESS_MODES``).

        ``config.frozen_message_count`` pins a prefix: the first N messages are
        returned byte-for-byte unchanged, while still being visible to cross-message
        transforms such as dedup. Callers that resend a growing conversation each turn
        should set it to the number of messages the provider has already cached, so
        compression does not rewrite the prefix and bust that cache. Must be a
        non-negative integer; anything else is a 400.

        Returns compressed messages + metrics.
        """
        from fastapi.responses import JSONResponse

        # Compress-turn extensions (headroom/proxy/compress_turn.py). A
        # registered contract — the built-in gateway turn contract, installed
        # by create_app through the same seam a third party would use — may
        # claim the body (`begin`), transform the outbound messages on the
        # executor, add response fields (`finish`) and take ownership of the
        # outcome (`commit`). With none claiming it — legacy mode — nothing
        # below this comment changes behaviour.
        from headroom.proxy.compress_turn import (
            CompressTurnError,
            begin_compress_turn,
            run_turn_transform,
        )
        from headroom.proxy.gateway_native import attach_view as attach_native_view
        from headroom.proxy.gateway_native import (
            native_count,
            view_breaks,
            view_count,
            view_recent,
            view_recent_at,
            view_shape,
        )
        from headroom.proxy.gateway_responses import build_view as build_responses_view
        from headroom.proxy.gateway_responses import carries_view as carries_responses_view
        from headroom.proxy.gateway_responses import is_responses_body
        from headroom.proxy.gateway_responses import lift_additional_tools as lift_responses_tools
        from headroom.proxy.gateway_responses import mark_view as mark_responses_view
        from headroom.proxy.gateway_turn import provider_for_body
        from headroom.proxy.helpers import RequestBodyTooLarge, _read_request_json
        from headroom.tokenizers.base import hook_token_counts

        def _compress_response(
            payload: dict[str, Any], headers: dict[str, str] | None = None
        ) -> JSONResponse:
            # Only omit the legacy projection when the negotiated response
            # includes the complete provider body, including on bypass.
            echo = payload.get("gateway")
            if (
                isinstance(echo, dict)
                and echo.get("compact_response") is True
                and isinstance(payload.get("body"), dict)
            ):
                payload.pop("messages", None)
            return JSONResponse(payload, headers=headers)

        def _gateway_invalid(e: CompressTurnError) -> JSONResponse:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request", "message": e.message}},
            )

        def _begin_turn(body: Any):
            if not isinstance(body, dict):
                return None
            return begin_compress_turn(
                proxy=self,
                request=request,
                body=body,
                client=classify_client(dict(request.headers)),
            )

        # Bypass headers: ``x-headroom-bypass: true`` or, as on the proxy door,
        # ``x-headroom-mode: passthrough`` (GW-209).
        if self._headroom_bypass_enabled(request.headers):
            try:
                body = await _read_request_json(request)
            except RequestBodyTooLarge:
                raise
            except (json.JSONDecodeError, ValueError) as e:
                return JSONResponse(
                    status_code=400,
                    content={"error": invalid_request_body_message(e)},
                )
            messages = body.get("messages", [])
            _bypass_payload = {
                "messages": messages,
                "tokens_before": 0,
                "tokens_after": 0,
                "tokens_saved": 0,
                "compression_ratio": 1.0,
                "transforms_applied": [],
                "ccr_hashes": [],
            }
            try:
                _bypass_turn = _begin_turn(body)
            except CompressTurnError as e:
                return _gateway_invalid(e)
            if _bypass_turn is not None:
                _bypass_payload.update(_bypass_turn.fail_open_fields(messages))
            return _compress_response(_bypass_payload)

        try:
            body = await _read_request_json(request)
        except RequestBodyTooLarge:
            raise
        except Exception:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "type": "invalid_request",
                        "message": "Invalid JSON in request body.",
                    }
                },
            )

        # A Responses body (Codex) carries `input`, not `messages`. Give the
        # pipeline a chat-shaped view of its text slots and leave the original
        # `input` in place: `build_provider_body` rebuilds the same view to put
        # the compressed text back, so nothing outside these two points needs
        # to know which wire shape arrived. See `gateway_responses`.
        # Gemini `contents` and Bedrock Converse get the same kind of view;
        # see `gateway_native`.
        if is_responses_body(body):
            lift_responses_tools(body)
            body["messages"] = build_responses_view(body).messages
            mark_responses_view(body)
        elif isinstance(body, dict):
            attach_native_view(body)

        messages = body.get("messages")
        model = body.get("model")

        if messages is None:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "type": "invalid_request",
                        "message": "Missing required field: messages or input",
                    }
                },
            )

        if model is None:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "type": "invalid_request",
                        "message": "Missing required field: model",
                    }
                },
            )

        try:
            _turn = _begin_turn(body)
        except CompressTurnError as e:
            return _gateway_invalid(e)

        def _skipped(reason: str) -> JSONResponse:
            # The caller's messages, untouched, as a complete answer: zeroed
            # metrics, the skip reason, and (gateway mode) the contract keys.
            payload = {
                "messages": messages,
                "tokens_before": 0,
                "tokens_after": 0,
                "tokens_saved": 0,
                "compression_ratio": 1.0,
                "transforms_applied": [],
                "transforms_summary": {},
                "ccr_hashes": [],
                "compression_skipped": True,
                "skip_reason": reason,
            }
            if _turn is not None:
                payload.update(_turn.fail_open_fields(messages))
            return _compress_response(payload)

        # ``config.optimize: false`` (GW-209): forward this turn as sent.
        _config = body.get("config")
        if isinstance(_config, dict) and _config.get("optimize") is False:
            return _skipped("compression_disabled")

        if not messages:
            _empty_payload = {
                "messages": [],
                "tokens_before": 0,
                "tokens_after": 0,
                "tokens_saved": 0,
                "compression_ratio": 1.0,
                "transforms_applied": [],
                "ccr_hashes": [],
            }
            if _turn is not None:
                _empty_payload.update(_turn.fail_open_fields([]))
            return _compress_response(_empty_payload)

        start_time = time.time()
        headers = dict(request.headers)
        tags = extract_tags(headers)
        # Served before the readiness sequence finished (Kompress loading,
        # primes running): answered as usual, labelled so it shows in the log.
        _readiness = getattr(self, "readiness", None)
        _warming = bool(_readiness is not None and _readiness.warming)
        if _warming:
            tags[READINESS_WARMING_LABEL] = "1"
        client = classify_client(headers)
        # Initialized before the try so the TimeoutError handler can branch on
        # it even if the failure happened before session parsing.
        session_id = None
        derived_session = False
        # A timed-out session turn must not record state the caller never
        # received: the worker checks ``abandoned`` under ``commit_lock``
        # before it records, and the timeout handler sets it under the same
        # lock. A turn that was already recording when its deadline passed
        # (a slow shared-store publish) is answered with what it recorded,
        # never a 503: ``committed`` holds its return value.
        abandoned = threading.Event()
        commit_lock = threading.Lock()
        committed: list[Any] = []
        # Allocated before the executor so the extension stages it emits and
        # the turn's outcome share one id.
        compress_request_id: str | None = None

        try:
            # Use OpenAI pipeline (messages are in OpenAI format from TS SDK)
            # Allow optional token_budget to override model's context limit
            # (used by OpenClaw compact() and other callers that need tighter budgets)
            token_budget = body.get("token_budget")
            # Resolve the CONTEXT LIMIT against the model's own provider. This
            # route accepts either wire shape, and LiteLLM's `headroom` guardrail
            # passes Anthropic model names straight through
            # (claude-sonnet-4-5-..., bedrock/anthropic.claude-3-5-sonnet,
            # anthropic/claude-opus-4), where the OpenAI provider answers with its
            # 128K default instead of 200K+. Substring match is enough — no model
            # registry.
            #
            # Deliberately separate from tokenizer selection, which the derived
            # pipelines resolve per model from the tokenizer registry (see
            # _derived_compress_pipeline). Welding the two together would let a
            # tokenizer decision move `model_limit`, and `model_limit` feeds
            # context_pressure -> min_ratio: e.g. gpt-4-32k answered by the
            # Anthropic table is 8,192 instead of 32,768, a 4x under-estimate that
            # silently changes compression aggressiveness.
            model_name = model if isinstance(model, str) else str(model)
            limit_provider = (
                self.anthropic_provider
                if ("claude" in model_name.lower() or "anthropic" in model_name.lower())
                else self.openai_provider
            )
            context_limit = (
                token_budget
                if token_budget and isinstance(token_budget, int)
                else limit_provider.get_context_limit(model)
            )
            # Extract CompressConfig options from request body
            compress_config = body.get("config", {})
            if not isinstance(compress_config, dict):
                compress_config = {}
            compress_user_messages = compress_config.get("compress_user_messages", False)
            target_ratio = compress_config.get("target_ratio")
            protect_recent = compress_config.get("protect_recent")
            protect_analysis_context = compress_config.get("protect_analysis_context")
            # Leading messages already in the provider's prompt cache. Callers that
            # resend a growing conversation every turn (agent loops) need to pin the
            # prefix they have already paid for: without it the router compresses old
            # messages harder as the conversation grows, so their bytes change and the
            # cache misses from that point on. `protect_recent` guards the other end of
            # the list and cannot express this.
            frozen_message_count = compress_config.get("frozen_message_count")
            if frozen_message_count is not None and (
                isinstance(frozen_message_count, bool)
                or not isinstance(frozen_message_count, int)
                or frozen_message_count < 0
            ):
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": {
                            "type": "invalid_request",
                            "message": (
                                f"Invalid config.frozen_message_count: {frozen_message_count!r}. "
                                "Expected a non-negative integer."
                            ),
                        }
                    },
                )
            # Session-aware sidecar mode (opt-in): with a session id the
            # endpoint keeps the byte-replay state ITSELF — the same
            # per-session machinery the proxy path uses (compression cache +
            # prefix tracker, with the registry's TTL/LRU lifecycle) — so a
            # gateway that owns routing (e.g. Kong) can resend the RAW
            # conversation every turn and still get a byte-identical prefix
            # back. Contract: the caller forwards the returned messages
            # verbatim, and may relay provider usage via POST /v1/usage for
            # telemetry/attribution. Without a session id, behaviour is the
            # stateless contract, unchanged.
            session_id = compress_config.get("session_id")
            # The x-headroom-session-id header is honored only behind an
            # explicit env opt-in: deployments whose gateways already stamp
            # that header on ALL traffic (it is the documented proxy-path
            # session key) would otherwise silently flip stateless callers
            # into session mode on upgrade — and a header value shared across
            # conversations (Claude Code subagents do exactly this) would
            # blend unrelated conversations into one replay state.
            if session_id is None and os.environ.get(
                "HEADROOM_COMPRESS_SESSION_FROM_HEADER", ""
            ).lower() in ("1", "true"):
                session_id = request.headers.get("x-headroom-session-id")
            # A gateway turn (a claimed contract: it forwards the returned body
            # verbatim and retries a 503) from Claude Code, or from a gateway
            # that declares session affinity, runs in session mode, as on the
            # proxy door. The affinity default does not count: only an
            # explicit ``true`` says the gateway pins the conversation. Legacy
            # callers and user-message rewrites (refused in session mode
            # below) stay stateless.
            if session_id is None and _turn is not None and not compress_user_messages:
                _gateway_block = body.get("gateway")
                session_id = _derived_compress_session_id(
                    request,
                    body,
                    model_name,
                    affinity=isinstance(_gateway_block, dict)
                    and _gateway_block.get("session_affinity") is True,
                )
                derived_session = session_id is not None
            if session_id is not None and (
                not isinstance(session_id, str) or not session_id.strip() or len(session_id) > 256
            ):
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": {
                            "type": "invalid_request",
                            "message": (
                                f"Invalid config.session_id: {session_id!r}. "
                                "Expected a non-empty string of at most 256 characters."
                            ),
                        }
                    },
                )
            if session_id is not None and compress_user_messages:
                # User/assistant rewrites are not content-addressed (the
                # session cache replays tool_result content only), so once the
                # tracker's overlay snapshots expire a rewritten user message
                # would come back in RAW form — a guaranteed prefix bust inside
                # the tracker-TTL/cache-TTL window. Refuse the combination
                # rather than bust later.
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": {
                            "type": "invalid_request",
                            "message": (
                                "config.compress_user_messages is not supported with "
                                "config.session_id: user-message rewrites cannot be "
                                "byte-replayed across turns, which would bust the "
                                "provider prompt cache."
                            ),
                        }
                    },
                )
            # Mode selection. Default is marker-free (see _no_ccr_pipeline):
            # no caller of this route can resolve a CCR marker unless it opts in
            # with mode="ccr", which restores the full marker + store behaviour.
            mode = compress_config.get("mode")
            if mode is not None and mode not in COMPRESS_MODES:
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": {
                            "type": "invalid_request",
                            "message": (
                                f"Invalid config.mode: {mode!r}. "
                                f"Valid values are: {', '.join(COMPRESS_MODES)} "
                                "(or omit config.mode for the default marker-free mode)."
                            ),
                        }
                    },
                )
            # A Gemini or Converse body cannot carry `headroom_retrieve` (its
            # tools are forwarded untouched) and gets no re-drive, so a CCR
            # marker in it would point at content the model can never fetch.
            native = view_shape(body)
            if mode == "ccr" and native:
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": {
                            "type": "invalid_request",
                            "message": (
                                f"config.mode='ccr' is not supported for {native} bodies: "
                                "Headroom cannot add its retrieval tool to a native Gemini "
                                "or Bedrock Converse request, so the model could not "
                                "resolve a CCR marker. Use lossless, lossy_inline or "
                                "lossless_then_lossy, or omit config.mode for the default "
                                "marker-free mode."
                            ),
                        }
                    },
                )
            if mode == "lossless":
                pipeline = self._lossless_pipeline()
            elif mode in ("lossy_inline", "lossless_then_lossy"):
                pipeline = self._lossy_inline_pipeline()
            elif mode == "ccr":
                # Markers + store writes wanted, so inherit the live router config
                # unchanged — but as a DERIVED pipeline, not `openai_pipeline`
                # itself, so the per-model registry tokenizer applies here too.
                # Sharing the request path's instance pinned the OpenAI counter,
                # which reports zero for Anthropic content blocks. Costs this mode
                # its own (cold) compression cache; correct metrics win.
                pipeline = self._ccr_pipeline()
            else:
                pipeline = self._no_ccr_pipeline()

            pipeline_kwargs: dict = {
                "model_limit": context_limit,
                **proxy_pipeline_kwargs(self.config),
            }
            # A native or Responses body's pipeline numbers view messages, so a
            # dedup pointer would name a message the model does not see: on
            # Codex, `same as msg 10` pointed at a reasoning item while the
            # original read was input item 9, and nothing numbers items.
            if mode == "lossless" or native or carries_responses_view(body):
                pipeline_kwargs["cross_turn_dedup_recoverable"] = False
            if compress_user_messages:
                pipeline_kwargs["compress_user_messages"] = True
            if target_ratio is not None:
                pipeline_kwargs["target_ratio"] = float(target_ratio)
            # Both counts are in the caller's messages; a native body's
            # pipeline sees view messages.
            if protect_recent is not None:
                pipeline_kwargs["protect_recent"] = view_recent(body, int(protect_recent))
            if protect_analysis_context is not None:
                pipeline_kwargs["protect_analysis_context"] = bool(protect_analysis_context)
            # A native model message with no view content still ends a turn.
            turn_breaks = view_breaks(body)
            if turn_breaks:
                pipeline_kwargs["turn_breaks"] = turn_breaks
            if frozen_message_count is not None:
                frozen_message_count = view_count(body, frozen_message_count)
                pipeline_kwargs["frozen_message_count"] = frozen_message_count

            # Sidecar session pre-work: swap in previously-computed compressed
            # bytes (Zone 1), then freeze the ENTIRE locally-replayable prefix
            # (`compute_frozen_count`). This deliberately differs from the
            # proxy path's `min(tracker, cache)` posture: in sidecar mode,
            # whatever this endpoint previously RETURNED is the provider's
            # cache contract, so every already-returned message must come back
            # byte-identical — recompressing it (even "better") is a bust.
            # Over-freezing relative to the provider's actual cache only
            # forgoes tail compression; it can never bust. The tracker's
            # /v1/usage-fed freeze count is deliberately NOT a freeze floor —
            # freezing a message whose cache entry was evicted would forward
            # raw original bytes. An explicit config.frozen_message_count
            # still wins when larger: the caller may know more about the
            # provider cache than local state does.
            comp_cache = None
            session_tracker = None
            _session_cache_ttl: int | None = None
            _replay = prefix_replay_enabled()
            if _replay:
                _replay_tenant = memo_tenant(resolve_tenant_key(request)[0], request.headers)
            from headroom.ccr_http import legacy_references, session_key

            # A replay turn stores no history, so there is no other
            # conversation to fork away from: the derived id stands.
            if derived_session and not _replay:

                def _stored_history(candidate: str) -> Any:
                    key = session_key(candidate)
                    tracker = self.session_tracker_store.peek(key)
                    shared = self.shared_compress_sessions
                    if shared is not None:
                        tracker = shared.fetch(self.session_tracker_store, key, tracker) or tracker
                    return tracker.get_last_original_messages() if tracker is not None else None

                # The lookup reads the shared session store (Redis): off the
                # event loop. Advisory, so a timeout keeps the derived id and
                # the turn's own check under the session locks still applies.
                try:
                    session_id = await self._run_compression_in_executor(
                        functools.partial(
                            _derived_session_fork, session_id, messages, _stored_history
                        ),
                        timeout=COMPRESSION_TIMEOUT_SECONDS,
                    )
                except TimeoutError:
                    logger.warning(
                        "[compress:%s] derived-session fork lookup timed out; "
                        "using the derived id as is",
                        safe_id(session_id),
                    )
            # Namespaced with a NUL separator so sidecar sessions can
            # never collide with proxy-path session ids: NUL cannot
            # appear in an HTTP header value, so no client-supplied
            # x-headroom-session-id on the proxy path can spoof its way
            # into a sidecar session's tracker or replay cache (the same
            # trick SessionTrackerStore uses for its synthetic lineage
            # keys). A plain "compress:" string prefix was spoofable.
            _session_key = session_key(session_id) if session_id else None
            if _session_key is not None and not _replay:
                _tracker_provider = provider_for_body(body, model_name)
                comp_cache = self._get_compression_cache(_session_key)
                # Keep the session as long as the provider keeps its cache: a
                # 1h-cached Claude Code session idle past the 600 s default
                # would be recompressed and bust a live cache.
                if _tracker_provider == "anthropic":
                    from headroom.transforms.cold_prefix import anthropic_cache_ttl_seconds

                    _session_cache_ttl = anthropic_cache_ttl_seconds(
                        model_name, messages, body.get("system")
                    )
                session_tracker = self.session_tracker_store.get_or_create(
                    _session_key, _tracker_provider, _session_cache_ttl
                )
                # With the idle gap since the last turn, the cache TTL lets the
                # net-cost gate (off unless HEADROOM_NET_COST_POLICY) see a
                # provider cache that has lapsed, as on the proxy door.
                pipeline_kwargs["idle_seconds"] = getattr(
                    session_tracker, "_idle_seconds_at_fetch", 0.0
                )
                pipeline_kwargs["cache_ttl_seconds"] = _session_cache_ttl
                # The user's question lets transforms keep the tool-output
                # rows relevant to it, as on the proxy door. It changes every
                # turn, so only a session turn gets it: the session replays
                # what it returned before, where a stateless turn would
                # recompress earlier tool output under the new question and
                # rewrite bytes the provider cached.
                from headroom.utils import extract_user_query

                pipeline_kwargs["context"] = extract_user_query(messages)
                _loop = asyncio.get_running_loop()

            await bind_file_session(self, _session_key)
            # A claimed turn prepares its executor-side work here (tokenizer,
            # hooks, scope binding) — CPU-bound parts run inside the closures
            # below with the rest of the turn.
            if _turn is not None:
                if hasattr(_turn, "conversation"):
                    try:
                        _turn.conversation = conversation_from("compress", session_id)
                    except AttributeError:
                        logger.debug(
                            "compress turn %s has a read-only conversation; left as is",
                            type(_turn).__name__,
                        )
                _turn.prepare(model_name=model_name, tags=tags, config=self.config)

            compress_request_id = (
                await self._next_request_id()
                if hasattr(self, "_next_request_id")
                else f"compress_{int(time.time())}"
            )

            def _emit_send_stages(final, result, *, prefix_stable_only=False):
                # The proxy door's INPUT_COMPRESSED and PRE_SEND stages, so
                # stage-based extensions (codecs, recorders) see gateway turns
                # too, after compression and before turn hooks as on the
                # proxy. Unlike the proxy they run on the compression executor
                # thread, not the event loop: a session turn must record the
                # bytes they return under its lock, which the loop could only
                # do by holding a thread lock across an await. Tools and
                # headers are not offered: the gateway turn owns those.
                for stage, metadata in (
                    (
                        PipelineStage.INPUT_COMPRESSED,
                        {
                            "tokens_before": result.tokens_before,
                            "tokens_after": result.tokens_after,
                            "transforms_applied": result.transforms_applied,
                            # Read-only reference for recording extensions.
                            "original_messages": messages,
                        },
                    ),
                    (PipelineStage.PRE_SEND, {"path": "/v1/compress", "stream": False}),
                ):
                    event = self.pipeline_extensions.emit(
                        stage,
                        operation="proxy.compress",
                        request_id=compress_request_id or "",
                        provider=provider_for_body(body, model_name),
                        model=model_name,
                        messages=final,
                        metadata=metadata,
                        prefix_stable_only=prefix_stable_only,
                    )
                    if event.messages is not None:
                        final = event.messages
                return final

            # Whether the returned ``tokens_after`` was counted over the FINAL,
            # post-hook messages (so it already includes any text a hook added).
            # Set by whichever closure runs; read after the executor.
            _after_counts_hook = [False]

            @hook_token_counts()
            def _run_stateless():
                result = pipeline.apply(messages=messages, model=model, **pipeline_kwargs)
                final = _emit_send_stages(result.messages, result)
                tokens_after = result.tokens_after
                if final is not result.messages:
                    from headroom.tokenizers import get_tokenizer

                    tokens_after = get_tokenizer(model_name).count_messages(final)
                if _turn is not None:
                    final = _turn.transform(final)
                    if _turn.folded_messages:
                        tokens_after = _turn.count_messages(final, tokens_after)
                        _after_counts_hook[0] = True
                return (
                    result,
                    final,
                    result.tokens_before,
                    tokens_after,
                    None,
                )

            @hook_token_counts()
            def _run_session_turn():
                # One sidecar turn as a single executor-side block: every step
                # here is CPU-bound (content hashing, deep compares, token
                # counts, full-transcript deepcopies) and must stay off the
                # event loop for the same reason pipeline.apply does (#718).
                # The per-session lock serializes contract-violating
                # concurrent turns so an older in-flight turn cannot tear or
                # overwrite a newer turn's tracker snapshots mid-flight.
                # Cache management (freeze + swap + overlay) lives in the
                # shared session engine — one brain for this path and the
                # proxy request paths.
                from headroom.proxy.session_engine import (
                    FREEZE_POLICY_REPLAYABLE,
                    finalize_turn,
                    prepare_turn,
                )

                # TIMED acquire, strictly shorter than the executor timeout:
                # an untimed `with lock:` here lets one slow session's
                # 503-driven retries park executor workers doing no work —
                # each blocked worker records timeout debt and can arm the
                # compression quarantine for ALL traffic. Failing fast maps
                # to the same TimeoutError → session-mode 503 → retry path.
                if not comp_cache.session_turn_lock.acquire(
                    timeout=_SESSION_TURN_LOCK_TIMEOUT_SECONDS
                ):
                    raise TimeoutError(
                        f"session turn lock busy for {session_id!r} "
                        "(a previous turn for this session is still running)"
                    )
                shared = self.shared_compress_sessions
                shared_lock = ""
                try:
                    nonlocal session_tracker
                    from headroom.cache.compression_store import ccr_ttl_at_least
                    from headroom.cache.prefix_tracker import seed_restored_compression_cache

                    if shared is not None:
                        # The in-process lock covers this replica only; with a
                        # shared store another replica may run this session too.
                        shared_lock = shared.lock(
                            _session_key,
                            _SESSION_TURN_LOCK_TIMEOUT_SECONDS,
                            COMPRESSION_TIMEOUT_SECONDS + _SESSION_TURN_LOCK_TIMEOUT_SECONDS,
                        )
                        # Another replica may have served this session's last
                        # turn: take its tracker when it is newer than ours.
                        newer = shared.fetch(
                            self.session_tracker_store, _session_key, session_tracker
                        )
                        if newer is not None:
                            # Published on the event loop, which owns admission
                            # and eviction, and only while the tracker this turn
                            # started from is still the one under the key: a
                            # session evicted meanwhile stays evicted.
                            _loop.call_soon_threadsafe(
                                self.session_tracker_store.install_if_current,
                                _session_key,
                                session_tracker,
                                newer,
                            )
                            session_tracker = newer
                            # The last turn ran on another replica: the idle gap
                            # is since then, not since this replica's fetch.
                            pipeline_kwargs["idle_seconds"] = newer.seconds_since_activity()
                    session_tracker.observe_cache_ttl(_session_cache_ttl)
                    prev_original = session_tracker.get_last_original_messages()
                    prev_returned = session_tracker.get_last_forwarded_messages()
                    # Under both session locks: a derived session whose stored
                    # history this transcript does not extend (a fork race, or
                    # a tracker that expired before its compression cache)
                    # starts over, so nothing learned for another conversation
                    # is replayed. The turn runs on an empty cache and the
                    # session's own is cleared only when the turn records, so
                    # a timed-out turn leaves it as it was.
                    reset = False
                    if derived_session:
                        from headroom.cache.prefix_tracker import (
                            RELATION_DIVERGED,
                            classify_history_relation,
                        )

                        if prev_original:
                            reset = (
                                classify_history_relation(messages, prev_original).kind
                                == RELATION_DIVERGED
                            )
                        else:
                            reset = comp_cache.get_stats()["entries"] > 0
                    turn_cache = comp_cache
                    if reset:
                        from headroom.cache.compression_cache import CompressionCache

                        logger.info(
                            "[compress:%s] transcript does not extend the session's; "
                            "resetting its replay state",
                            session_id,
                        )
                        turn_cache = CompressionCache()
                        prev_original = prev_returned = None
                    else:
                        seed_restored_compression_cache(session_tracker, comp_cache)
                    prep = prepare_turn(
                        turn_cache,
                        messages,
                        policy=FREEZE_POLICY_REPLAYABLE,
                        explicit_frozen=frozen_message_count,
                    )
                    session_frozen = prep.frozen_message_count
                    pipeline_kwargs["frozen_message_count"] = session_frozen
                    # finalize_turn below replays last turn's forwarded prefix,
                    # which is what lets the router compress the final
                    # message's cache_control tool_result (contract 1).
                    pipeline_kwargs["prefix_replay_guaranteed"] = True
                    with ccr_ttl_at_least(_session_ccr_ttl(session_tracker)):
                        result = pipeline.apply(
                            messages=prep.pipeline_input, model=model, **pipeline_kwargs
                        )
                    # Replay last turn's exact returned prefix over any drift
                    # the pipeline introduced — byte-identical is the contract
                    # the caller forwards on.
                    turn = finalize_turn(result.messages, messages, prev_original, prev_returned)
                    # A replay can carry an earlier turn's cache_control marker
                    # after the caller moved its breakpoint forward, and
                    # Anthropic rejects more than four. Keep message markers at
                    # the caller's current positions, as the /v1/messages
                    # handler does after its own replay. The gateway's finish
                    # step still enforces the hard budget on the whole body.
                    from headroom.cache.prefix_tracker import normalize_message_cache_control

                    final = normalize_message_cache_control(
                        turn.messages,
                        prev_returned,
                        client_messages=messages,
                        place_unmarked=False,
                    )
                    final = _emit_send_stages(final, result)
                    if _turn is not None:
                        # AFTER the replay overlay, BEFORE update_from_result /
                        # record_returned: the turn's output is what the caller
                        # forwards, so it must be what next turn's snapshot
                        # replays. A hook that is not a pure function of its
                        # input would bust the prefix here, so the turn puts
                        # back any message it changed inside what last turn
                        # returned (before its history repair runs).
                        final = run_turn_transform(_turn, final, sent=prev_returned)
                    _renew_session_ccr(session_tracker, final)
                    # Savings are reported against the caller's RAW payload,
                    # not the cache-swapped pipeline input: on a warm turn the
                    # swap has already shrunk the input before the pipeline
                    # counts it, which made every warm turn report ~0 saved.
                    try:
                        from headroom.tokenizers import get_tokenizer

                        _tok = get_tokenizer(model_name)
                        raw_tokens_before = _tok.count_messages(messages)
                        final_tokens_after = _tok.count_messages(final)
                        _after_counts_hook[0] = True
                    except Exception as e:
                        # Fail-open, but LOUD: this fallback reverts to the
                        # pipeline's counts of the cache-swapped input, which
                        # silently resurrects the ~0-saved warm-turn bug the
                        # raw recount exists to fix — per-model, so it can
                        # hide indefinitely without this log.
                        logger.warning(
                            "[compress:%s] raw-payload token recount failed for "
                            "model %s (%s: %s); savings for this turn are "
                            "reported against the cache-swapped input",
                            session_id,
                            safe_id(model_name),
                            type(e).__name__,
                            e,
                        )
                        raw_tokens_before = result.tokens_before
                        final_tokens_after = result.tokens_after
                    with commit_lock:
                        if abandoned.is_set():
                            raise TimeoutError(
                                f"session turn for {session_id!r} finished after its deadline; "
                                "nothing recorded"
                            )
                        if reset:
                            comp_cache.clear()
                        comp_cache.update_from_result(messages, final)
                        # Record this turn's result as the new "last returned"
                        # — the sidecar equivalent of "last forwarded",
                        # captured at return time because whatever we hand
                        # back IS what the caller sends upstream.
                        session_tracker.record_returned(messages, final)
                        if shared is not None:
                            shared.publish(
                                self.session_tracker_store, _session_key, session_tracker
                            )
                        info = {
                            "id": session_id,
                            "frozen_message_count": native_count(body, session_frozen),
                            "cached_prefix_replayed": turn.replayed,
                        }
                        committed.append(
                            (result, final, raw_tokens_before, final_tokens_after, info)
                        )
                    return committed[0]
                finally:
                    try:
                        if shared is not None:
                            shared.unlock(_session_key, shared_lock)
                    finally:
                        comp_cache.session_turn_lock.release()

            def _run_replay_turn():
                # HEADROOM_PREFIX_MODE=replay: no session memory. Earlier tails
                # are recomputed from the request (headroom.cache.prefix_replay).
                # An explicit frozen_message_count is ignored: a frozen message
                # would go out raw where an earlier turn sent it compressed.
                # The breaks grow every turn, so they stay out of the memo scope;
                # the memo key already follows the tail boundaries they set.
                kwargs = {
                    k: v
                    for k, v in pipeline_kwargs.items()
                    if k not in ("frozen_message_count", "turn_breaks")
                }
                kwargs["prefix_replay_guaranteed"] = True
                # A native body's protect_recent counts native messages: each
                # earlier turn gets the view window it had when it was latest.
                native_recent = (
                    int(protect_recent) if native and protect_recent is not None else None
                )

                def apply(msgs, frozen):  # noqa: ANN001, ANN202
                    call = {**kwargs, "turn_breaks": turn_breaks}
                    if native_recent is not None:
                        call["protect_recent"] = view_recent_at(body, native_recent, len(msgs))
                    return pipeline.apply(
                        messages=msgs, model=model, frozen_message_count=frozen, **call
                    )

                result = replay_apply(
                    apply,
                    messages,
                    tenant=_replay_tenant,
                    pipeline=f"compress:{mode}",
                    model=model,
                    kwargs=kwargs,
                    # The window depends on native boundaries the memo key
                    # (view messages only) cannot see.
                    use_memo=native_recent is None,
                    breaks=turn_breaks,
                )
                # No stored copy says what an earlier turn sent, so send stages
                # and hooks run again over the whole history. That returns the
                # same prefix as long as each one's output for message i
                # depends only on messages 0..i; the ones that declare
                # ``prefix_stable = False`` are skipped.
                final = _emit_send_stages(result.messages, result, prefix_stable_only=True)
                if _turn is not None:
                    final = run_turn_transform(_turn, final, sent=None)
                from headroom.tokenizers import get_tokenizer

                tok = get_tokenizer(model_name)
                _after_counts_hook[0] = True
                # Same keys as a tracked session: nothing is frozen by count and
                # nothing is replayed from storage.
                info = (
                    {
                        "id": session_id,
                        "frozen_message_count": 0,
                        "cached_prefix_replayed": False,
                        "prefix_mode": "replay",
                    }
                    if session_id
                    else None
                )
                return (
                    result,
                    final,
                    tok.count_messages(messages),
                    tok.count_messages(final),
                    info,
                )

            if _replay:
                _runner = _run_replay_turn
            else:
                _runner = _run_session_turn if session_id else _run_stateless
            _input_references = legacy_references(messages)
            # Offload the CPU-bound work to the bounded compression executor
            # (mirrors the request handlers above). Running it inline blocked
            # the single event loop on a large payload, so even GET /health
            # stalled until it finished (#718). The executor also enforces a
            # timeout so a too-large body fails fast instead of hanging.
            try:
                (
                    result,
                    final_messages,
                    tokens_before,
                    tokens_after,
                    session_info,
                ) = await self._run_compression_in_executor(
                    _runner,
                    timeout=COMPRESSION_TIMEOUT_SECONDS,
                )
            except TimeoutError:
                # Only a tracked turn records; a replay or stateless turn has
                # nothing to answer with.
                if not session_id or _replay:
                    raise

                def _abandon_or_take() -> Any:
                    # Waits out a commit in progress; then either the turn
                    # recorded (answer with it) or it never will.
                    with commit_lock:
                        if committed:
                            return committed[0]
                        abandoned.set()
                        return None

                late = await asyncio.to_thread(_abandon_or_take)
                if late is None:
                    raise
                logger.warning(
                    "[compress:%s] session turn passed its %.0f s deadline while "
                    "recording; answered with what it recorded",
                    safe_id(session_id),
                    COMPRESSION_TIMEOUT_SECONDS,
                )
                result, final_messages, tokens_before, tokens_after, session_info = late

            ccr_hashes = _response_ccr_hashes(final_messages, result.markers_inserted)

            # Tools and message text a turn hook added are sent too: they reduce
            # the saving, and offset tools the hook removed (signed, clamped once).
            _hook_tool_saved = 0
            if _turn is not None:
                # Tool-schema compaction, folded into both endpoints as the chat
                # handlers do: the message counts never see tool bytes.
                _compacted_before = int(getattr(_turn, "compaction_tokens_before", 0) or 0)
                _compacted_after = int(getattr(_turn, "compaction_tokens_after", 0) or 0)
                if 0 < _compacted_after < _compacted_before:
                    tokens_before += _compacted_before
                    tokens_after += _compacted_after
                # A hook's system-prompt rewrite (Anthropic): a cut is a
                # prefix-priced tag, what it added reduces the saving.
                _system_cut = int(getattr(_turn, "system_tokens_before", 0) or 0) - int(
                    getattr(_turn, "system_tokens_after", 0) or 0
                )
                if _system_cut > 0:
                    tags[TURN_HOOK_SYSTEM_SAVED_TAG] = (
                        int(tags.get(TURN_HOOK_SYSTEM_SAVED_TAG, 0) or 0) + _system_cut
                    )
                else:
                    tokens_after -= _system_cut
                tokens_after += max(0, int(getattr(_turn, "tool_growth_tokens", 0) or 0))
                # Only a count of pre-hook messages lacks the text a hook added;
                # a recount of the final messages (stateless fold, session) has it.
                if not _after_counts_hook[0]:
                    tokens_after += max(0, int(getattr(_turn, "message_growth_tokens", 0) or 0))
                _hook_tool_saved = int(getattr(_turn, "hook_tool_saved_tokens", 0) or 0)
            latency_ms = (time.time() - start_time) * 1000
            _transforms_applied = list(result.transforms_applied or ())
            if _warming:
                _transforms_applied.append(READINESS_WARMING_LABEL)
            # The claimed turn adds its labels and response fields BEFORE the
            # outcome is built, so the outcome's transforms carry them.
            _finished = None
            if _turn is not None:
                _finished = _turn.finish(
                    messages=final_messages,
                    tokens_before=tokens_before,
                    transforms_applied=_transforms_applied,
                    mode=mode,
                    ccr_hashes=ccr_hashes,
                )
                _transforms_applied = list(_finished.transforms)
                if _finished.messages is not None:
                    final_messages = _finished.messages
            # Settle once, after finish: the signed delta less what the proxy
            # added (steering), so no tool credit is spent twice.
            # The forwarded body carries it, so it is in ``tokens_after`` too.
            _proxy_cost = _finished.proxy_cost_tokens if _finished is not None else 0
            tokens_after += _proxy_cost
            tokens_saved = net_hook_tool_saving(
                tokens_before - tokens_after,
                tags,
                _hook_tool_saved,
                proxy_cost=_proxy_cost,
            )
            # A session turn counts its saving against the raw payload, and a
            # stateless Responses body recompresses the whole transcript, so
            # both report the conversation's running total: keyed by
            # conversation, the funnel books only what is new this turn (see
            # conversation_savings). A Responses body that continues a
            # provider-held conversation sends only its increment, which is
            # already per-turn, and stays unkeyed.
            if session_id:
                _session_scope = f"compress\x00{session_id}"
                _conversation_key = (
                    savings_conversation_key(body, session_id=_session_scope)
                    if "input" in body
                    else turn_conversation_key(body, session_id=_session_scope)
                )
            else:
                _conversation_key = savings_conversation_key(body)
            _outcome = RequestOutcome(
                request_id=compress_request_id,
                provider="compress",
                model=model if isinstance(model, str) else str(model),
                original_tokens=tokens_before,
                optimized_tokens=tokens_after,
                output_tokens=0,
                tokens_saved=tokens_saved,
                conversation_key=_conversation_key,
                conversation_tokens_saved=tokens_saved if _conversation_key else None,
                attempted_input_tokens=tokens_before,
                total_latency_ms=latency_ms,
                overhead_ms=latency_ms,
                num_messages=len(messages) if isinstance(messages, list) else 0,
                transforms_applied=tuple(_transforms_applied or ()),
                waste_signals=(
                    result.waste_signals.to_dict()
                    if getattr(result, "waste_signals", None) is not None
                    else None
                ),
                pipeline_timing=getattr(result, "timing", None) or None,
                tags=tags,
                client=client,
            )
            # A claimed turn may take ownership of the outcome (a gateway waits
            # for the relayed usage); otherwise it is recorded now.
            _deferred = False
            if _turn is not None:
                _deferred = _turn.commit(
                    _outcome,
                    session_key=(_session_key if comp_cache is not None else None),
                    session_id=session_id,
                )
            if not _deferred:
                await self._record_request_outcome(_outcome)

            _payload = {
                "messages": final_messages,
                "tokens_before": tokens_before,
                "tokens_after": tokens_after,
                # Clamped like the telemetry above: the overlay's byte-replay
                # can legitimately return a slightly larger prefix than the
                # pipeline's best effort, and a negative "saved" here while
                # telemetry records 0 would be two answers for one number.
                "tokens_saved": tokens_saved,
                "compression_ratio": (tokens_after / tokens_before if tokens_before > 0 else 1.0),
                "transforms_applied": _transforms_applied,
                "transforms_summary": result.transforms_summary,
                "ccr_hashes": ccr_hashes,
            }
            if session_info is not None:
                _payload["session"] = session_info
            if (
                mode == "ccr"
                and getattr(self, "gateway_retrieval", None) is not None
                and not (legacy_references(final_messages) - _input_references)
            ):
                # Every reference this compression added is a gateway URL: none is
                # hash-keyed (the renderer leaves e.g. role "function" results and
                # the diff compressor's "Retrieve full diff" as they are). Text the
                # caller already sent is not ours. The LiteLLM callback uses the
                # result only when this is set.
                _payload["ccr_retrieval"] = "http"
            if _turn is not None:
                # Tool definitions kept out of the context (deferral, a hook's
                # tool shrink), which the message counts never see. The headline
                # /stats reports is tokens_saved + tool_tokens_saved. The
                # deferral share is an estimate (booked ``estimated``), so it is
                # also reported on its own for a caller that bills on measured
                # savings only.
                _payload["tool_tokens_saved"] = tool_schema_saved_from_tags(tags)
                try:
                    _deferred = int(tags.get("tool_search_deferred_tokens", 0) or 0)
                except (TypeError, ValueError):
                    _deferred = 0
                _payload["tool_tokens_deferred"] = max(0, _deferred)
            if _finished is not None and _finished.fields:
                _payload.update(_finished.fields)
            return _compress_response(_payload, headers=_finished.headers if _finished else None)
        except TimeoutError:
            self.metrics.record_compression_failed("timeout")
            if session_id:

                def _abandon() -> None:
                    with commit_lock:
                        abandoned.set()

                # Off the loop: the worker may hold the lock while it records.
                await asyncio.to_thread(_abandon)
                # Fail-open-with-originals is WRONG for a session call: the
                # caller would forward bytes the replay state does not know
                # about. A 503 tells the gateway to retry; the timed-out
                # worker cannot be cancelled, but once ``abandoned`` is set
                # it records nothing, so the retry starts from the state the
                # previous completed turn left.
                logger.warning(
                    "Compression timed out after %.0fs for session %r; "
                    "returning 503 (session mode cannot fail open without "
                    "desyncing replay state)",
                    COMPRESSION_TIMEOUT_SECONDS,
                    session_id,
                )
                # Same outcome recording as the stateless timeout path below:
                # session timeouts hit the largest transcripts, and skipping
                # the RequestOutcome here under-counts exactly those requests
                # when dashboards reconcile failure counters against outcomes.
                _timeout_latency_ms = (time.time() - start_time) * 1000
                await self._record_request_outcome(
                    RequestOutcome(
                        request_id=compress_request_id
                        or (
                            await self._next_request_id()
                            if hasattr(self, "_next_request_id")
                            else f"compress_{int(time.time())}"
                        ),
                        provider="compress",
                        model=model if isinstance(model, str) else str(model),
                        original_tokens=0,
                        optimized_tokens=0,
                        output_tokens=0,
                        tokens_saved=0,
                        attempted_input_tokens=0,
                        total_latency_ms=_timeout_latency_ms,
                        overhead_ms=_timeout_latency_ms,
                        num_messages=len(messages) if isinstance(messages, list) else 0,
                        tags=tags,
                        client=client,
                    )
                )
                return JSONResponse(
                    status_code=503,
                    headers={"Retry-After": _SESSION_RETRY_AFTER_SECONDS},
                    content={
                        "error": {
                            "type": "compression_timeout",
                            "message": (
                                "Compression timed out; retry this turn. "
                                "Session replay state remains consistent."
                            ),
                        }
                    },
                )
            logger.warning(
                "Compression timed out after %.0fs; failing open with original messages",
                COMPRESSION_TIMEOUT_SECONDS,
            )
            latency_ms = (time.time() - start_time) * 1000
            await self._record_request_outcome(
                RequestOutcome(
                    request_id=compress_request_id
                    or (
                        await self._next_request_id()
                        if hasattr(self, "_next_request_id")
                        else f"compress_{int(time.time())}"
                    ),
                    provider="compress",
                    model=model if isinstance(model, str) else str(model),
                    original_tokens=0,
                    optimized_tokens=0,
                    output_tokens=0,
                    tokens_saved=0,
                    attempted_input_tokens=0,
                    total_latency_ms=latency_ms,
                    overhead_ms=latency_ms,
                    num_messages=len(messages) if isinstance(messages, list) else 0,
                    tags=tags,
                    client=client,
                )
            )
            return _skipped("compression_timeout")
        except Exception as e:
            logger.exception("Compression failed: %s", e)
            await self.metrics.record_failed(provider="compress")
            return JSONResponse(
                status_code=503,
                content=public_errors.openai_error_body(
                    public_errors.classify_or_internal(e),
                    error_type="compression_error",
                ),
            )

    async def handle_compress_usage(self, request: Request) -> JSONResponse:
        """Relay of the provider's usage block for a sidecar compress session.

        POST /v1/usage
        Body: {"session_id": "...",
               "usage": {"cache_read_input_tokens": N,
                         "cache_creation_input_tokens": N}}

        The session-aware ``/v1/compress`` never sees the provider's response
        (the caller owns routing). This relay feeds the provider-confirmed
        numbers into the session's tracker — the same signal the proxy path
        reads from the response itself — powering cache-hit/miss attribution,
        idle-vs-prefix-change classification, and savings accounting for
        sidecar sessions.

        Deliberately NOT a freeze input: the compress path freezes exactly the
        locally-replayable prefix (``compute_frozen_count``), and raising that
        to a provider-confirmed count could freeze a message whose cache entry
        was evicted — which would forward raw original bytes and bust the very
        prefix the count vouched for. Optional: skipping this call costs
        telemetry fidelity, never correctness.
        """
        from fastapi.responses import JSONResponse

        from headroom.proxy.helpers import _read_request_json

        def _invalid(message: str) -> JSONResponse:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request", "message": message}},
            )

        try:
            body = await _read_request_json(request)
        except Exception:
            return _invalid("Invalid JSON in request body.")

        session_id = body.get("session_id")
        if not isinstance(session_id, str) or not session_id.strip() or len(session_id) > 256:
            return _invalid(
                "Missing or invalid session_id: expected a non-empty string "
                "of at most 256 characters."
            )
        usage = body.get("usage")
        if not isinstance(usage, dict):
            return _invalid("Missing or invalid usage: expected an object.")
        # OpenAI-shaped relays (Kong's log statistics, an OpenAI-mapped
        # gateway) carry the cache read under prompt_tokens_details.cached_tokens
        # or a flat cached_tokens. Map it to the Anthropic read field so the
        # relay is not a 400. OpenAI has no write signal, so the write field
        # stays absent and the only-present-field-is-zero rule below applies.
        if "cache_read_input_tokens" not in usage and "cache_creation_input_tokens" not in usage:
            _details = usage.get("prompt_tokens_details")
            if isinstance(_details, dict) and "cached_tokens" in _details:
                usage = {**usage, "cache_read_input_tokens": _details["cached_tokens"]}
            elif "cached_tokens" in usage:
                usage = {**usage, "cache_read_input_tokens": usage["cached_tokens"]}
        # A usage block carrying NEITHER cache field is a no-signal relay (an
        # OpenAI-style {"prompt_tokens": N} forwarded verbatim, for example).
        # Defaulting the absent fields to 0 would make update_from_response
        # treat it as a provider-confirmed fully-cold turn and wipe the
        # tracker's cached-prefix state — so absence of both is a 400, not 0.
        if "cache_read_input_tokens" not in usage and "cache_creation_input_tokens" not in usage:
            return _invalid(
                "usage must carry cache_read_input_tokens and/or "
                "cache_creation_input_tokens; a block with neither carries no "
                "cache signal and is not accepted."
            )

        def _token_field(name: str) -> int | None:
            value = usage.get(name, 0)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                return None
            return value

        cache_read = _token_field("cache_read_input_tokens")
        cache_write = _token_field("cache_creation_input_tokens")
        if cache_read is None or cache_write is None:
            return _invalid(
                "usage.cache_read_input_tokens and usage.cache_creation_input_tokens "
                "must be non-negative integers when present."
            )

        if prefix_replay_enabled():
            # Replay mode keeps no per-session tracker: the freeze comes from
            # the request itself, so there is nothing for the relay to feed.
            return JSONResponse(
                {"session_id": session_id, "applied": False, "reason": "prefix_replay"}
            )

        # Same NUL-separated namespace as handle_compress: unspoofable from
        # any HTTP header. peek() (never get_or_create) so a flood of novel
        # session ids cannot grow the tracker store — an unknown or expired
        # session is answered without leaving a footprint, and the session
        # keeps the provider its compress call inferred rather than a default
        # from here.
        from headroom.ccr_http import session_key

        _session_key = session_key(session_id)
        tracker = self.session_tracker_store.peek(_session_key)
        shared = self.shared_compress_sessions
        if shared is not None:
            # The session's last turn may have run on another replica. Fetched
            # under the turn lock (a local turn in flight must finish first),
            # installed here on the loop: the key may be new to this store.
            _local = tracker
            _lock_cache = self._peek_compression_cache(_session_key)

            def _fetch():
                lock = _lock_cache.session_turn_lock if _lock_cache is not None else None
                if lock is not None and not lock.acquire(
                    timeout=_SESSION_TURN_LOCK_TIMEOUT_SECONDS
                ):
                    return None
                try:
                    return shared.fetch(self.session_tracker_store, _session_key, _local)
                finally:
                    if lock is not None:
                        lock.release()

            try:
                newer = await self._run_compression_in_executor(
                    _fetch, timeout=COMPRESSION_TIMEOUT_SECONDS
                )
            except TimeoutError:
                newer = None  # answer from this replica's state, as without the store
            if newer is not None:
                current = self.session_tracker_store.peek(_session_key)
                if current is _local:
                    self.session_tracker_store.install(_session_key, newer)
                    tracker = newer
                else:
                    # A local turn installed a tracker meanwhile: it is newer.
                    tracker = current
        if tracker is None:
            return self._compress_usage_unknown_session(session_id)
        from headroom.paths import retains_content

        if not retains_content():
            # HEADROOM_STATE=none keeps no transcript to apply usage against;
            # the session is live, so say "not applied" rather than 404.
            return JSONResponse(
                {
                    "session_id": session_id,
                    "frozen_message_count": tracker.get_frozen_message_count(),
                    "applied": False,
                    "reason": "no_transcript_retained",
                }
            )
        # No create, no LRU bump: the cache is only needed for its turn lock.
        comp_cache = self._peek_compression_cache(_session_key)

        # A relay whose only present field is zero carries no positive cache
        # signal (an OpenAI-mapped gateway naturally sends
        # {"cache_read_input_tokens": 0} with no write field — OpenAI has no
        # write signal). Applying it would hit update_from_response's
        # total_cached == 0 branch and wipe the tracker's cached-prefix
        # state — a "provider-confirmed fully cold" reset the relay never
        # actually asserted. Only a relay with BOTH fields present may claim
        # a genuine fully-cold turn.
        _both_present = (
            "cache_read_input_tokens" in usage and "cache_creation_input_tokens" in usage
        )
        if cache_read + cache_write == 0 and not _both_present:
            return JSONResponse(
                {
                    "session_id": session_id,
                    "frozen_message_count": tracker.get_frozen_message_count(),
                    "applied": False,
                    "reason": "no_cache_signal",
                }
            )

        def _apply_usage():
            # Off the event loop (full-transcript deepcopies + per-message
            # token estimation live in update_from_response), and under the
            # session turn lock: an unlocked update here races the
            # executor-side compress turn — record_returned installs turn
            # N+1's snapshots, then this write would roll them back to turn
            # N's copies and the next overlay would refuse to replay.
            lock = comp_cache.session_turn_lock if comp_cache is not None else None
            if lock is not None and not lock.acquire(timeout=_SESSION_TURN_LOCK_TIMEOUT_SECONDS):
                raise TimeoutError(f"session turn lock busy for {session_id!r}")
            try:
                last_returned = tracker.get_last_forwarded_messages()
                if not last_returned:
                    return None
                tracker.update_from_response(
                    cache_read_tokens=cache_read,
                    cache_write_tokens=cache_write,
                    messages=last_returned,
                    original_messages=tracker.get_last_original_messages(),
                )
                if shared is not None:
                    shared.publish(self.session_tracker_store, _session_key, tracker)
                return tracker.get_frozen_message_count()
            finally:
                if lock is not None:
                    lock.release()

        try:
            frozen_count = await self._run_compression_in_executor(
                _apply_usage, timeout=COMPRESSION_TIMEOUT_SECONDS
            )
        except TimeoutError:
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "type": "session_busy",
                        "message": (
                            "A compress turn for this session is in flight; retry the usage relay."
                        ),
                    }
                },
            )
        if frozen_count is None:
            return self._compress_usage_unknown_session(session_id)
        return JSONResponse(
            {
                "session_id": session_id,
                "frozen_message_count": frozen_count,
                "applied": True,
            }
        )

    @staticmethod
    def _compress_usage_unknown_session(session_id: str):
        from fastapi.responses import JSONResponse

        # No compress state for this session: never seen, or the tracker's
        # session TTL reclaimed it. Note the byte-replay cache lives longer
        # than the tracker, so a 404 here does NOT mean the next /v1/compress
        # loses replay — only this telemetry relay landed nowhere.
        return JSONResponse(
            status_code=404,
            content={
                "error": {
                    "type": "unknown_session",
                    "message": (
                        f"No usage-tracking state for session {session_id!r} "
                        "(never seen, or expired). Compression replay for the "
                        "session may still be active; only this telemetry "
                        "relay landed nowhere."
                    ),
                }
            },
        )

    async def _maybe_compress_passthrough_responses(
        self, body: bytes, *, client: str | None = None
    ) -> bytes:
        """Compress an OpenAI Responses-shaped passthrough body, fail-open.

        Reuses the native `/v1/responses` compression path so custom
        wrapper-proxy routes get the same ContentRouter/Kompress treatment.
        Any parse/compression failure returns the original body unchanged so a
        catch-all request is never dropped by opting into compression.
        """
        try:
            payload = json.loads(body)
        except (json.JSONDecodeError, ValueError, TypeError):
            return body
        if not isinstance(payload, dict) or "input" not in payload:
            # Not a Responses payload (no `input` array) — leave it alone.
            return body

        model = str(payload.get("model") or "passthrough")
        request_id = await self._next_request_id()
        try:
            try:
                result = await self._compress_openai_responses_payload_in_executor(
                    payload,
                    model=model,
                    request_id=request_id,
                    client=client,
                )
            except TypeError as exc:
                if "unexpected keyword argument 'client'" not in str(exc):
                    raise
                result = await self._compress_openai_responses_payload_in_executor(
                    payload,
                    model=model,
                    request_id=request_id,
                )
            compressed_payload, modified, *_rest = result
        except Exception as exc:  # noqa: BLE001 — fail-open on any compressor error
            logger.warning(
                "[%s] passthrough Responses compression failed, forwarding verbatim: %s",
                request_id,
                exc,
            )
            return body
        if not modified:
            return body
        try:
            return json.dumps(
                compressed_payload,
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode("utf-8")
        except (TypeError, ValueError):
            return body

    async def _handle_backend_passthrough(
        self,
        body: dict[str, Any],
        headers: dict[str, str],
        backend: Any,
        wire_provider: str,
        model: str,
        request_id: str,
        start_time: float,
        tags: dict[str, str],
        *,
        force_stream: bool = False,
    ) -> Response:
        """Retain configured backend translation without request-side transforms."""
        from fastapi.responses import JSONResponse

        tags["passthrough_reason"] = "request_body_soft_limit"
        if body.get("stream", False) or force_stream:
            # No local tokenization ran. Zero is the existing "unmeasured"
            # convention; these finalizers separately record actual provider usage.
            if wire_provider == "openai":
                return await self._stream_openai_via_backend(
                    body,
                    headers,
                    model,
                    request_id,
                    start_time,
                    0,
                    0,
                    0,
                    [],
                    tags,
                    0,
                    backend=backend,
                )
            return await self._stream_response_bedrock(
                body,
                headers,
                wire_provider,
                model,
                request_id,
                0,
                0,
                0,
                [],
                tags,
                0,
                backend=backend,
            )

        try:
            response = (
                await backend.send_openai_message(body, headers)
                if wire_provider == "openai"
                else await backend.send_message(body, headers)
            )
            payload = response.body
            status_code = response.status_code
            response_headers = _sanitize_forwarded_response_headers(response.headers)
        except Exception as exc:
            logger.error("[%s] Backend passthrough failed: %s", request_id, exc)
            error = public_errors.classify_or_internal(exc)
            payload = (
                public_errors.openai_error_body(error, error_type="api_error")
                if wire_provider == "openai"
                else public_errors.anthropic_error_body(
                    error, request_id=str(request_id), error_type="api_error"
                )
            )
            status_code = 500
            response_headers = {}

        usage = _passthrough_usage_from_json(payload, wire_provider)
        input_tokens = usage.get("input_tokens", 0)
        cache_read = usage.get("cache_read_input_tokens", 0)
        cache_write = usage.get("cache_creation_input_tokens", 0)
        await self._record_request_outcome(
            RequestOutcome(
                request_id=request_id,
                provider=backend.name,
                model=model,
                original_tokens=input_tokens,
                optimized_tokens=input_tokens,
                provider_input_tokens=input_tokens,
                output_tokens=usage.get("output_tokens", 0),
                tokens_saved=0,
                attempted_input_tokens=0,
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
                cache_write_5m_tokens=usage.get("cache_creation_ephemeral_5m_input_tokens", 0),
                cache_write_1h_tokens=usage.get("cache_creation_ephemeral_1h_input_tokens", 0),
                uncached_input_tokens=max(0, input_tokens - cache_read - cache_write),
                status_code=status_code,
                total_latency_ms=(time.time() - start_time) * 1000,
                tags=tags,
                client=classify_client(headers),
            )
        )
        return JSONResponse(content=payload, status_code=status_code, headers=response_headers)

    async def handle_passthrough(
        self,
        request: Request,
        base_url: str,
        endpoint_name: str | None = None,
        provider: str | None = None,
        *,
        verbatim: bool = False,
        openai_key_fallback: bool = False,
        _upstream_request: httpx.Request | None = None,
        _model: str | None = None,
        _start_time: float | None = None,
    ) -> Response:
        """Pass through request unchanged.

        Args:
            request: The incoming request
            base_url: The upstream API base URL
            endpoint_name: Optional name for stats tracking (e.g., "models", "embeddings")
            provider: Optional provider name for stats (e.g., "openai", "anthropic", "gemini")
            verbatim: Skip the opt-in ``compress_passthrough`` Responses
                compressor, so the body reaches the upstream unchanged.
            openai_key_fallback: Apply the destination-scoped ``OPENAI_API_KEY``
                fallback after Copilot auth (native OpenAI handlers only).
        """
        from fastapi.responses import Response

        if (
            _upstream_request is None
            and endpoint_name in {"streamGenerateContent", "streamRawPredict"}
            and provider
        ):
            return await self._handle_streaming_passthrough(
                request=request,
                base_url=base_url,
                endpoint_name=endpoint_name,
                provider=provider,
            )

        start_time = _start_time if _start_time is not None else time.time()
        path = request.url.path
        if request.method == "POST" and path.endswith(_BILLABLE_PASSTHROUGH_SUFFIXES):
            refuse_if_over_budget(self.cost_tracker)
        if provider == "anthropic" and endpoint_name == "models" and path.startswith("/v1/models/"):
            from headroom.providers.anthropic import sanitize_anthropic_model_id

            raw_model_id = path[len("/v1/models/") :]
            clean_model_id = sanitize_anthropic_model_id(unquote(raw_model_id))
            if clean_model_id != unquote(raw_model_id):
                path = "/v1/models/" + quote(clean_model_id, safe="")
        from headroom.providers.wrap_registry import resolve_origin_passthrough_url

        # Wrap targets that build full gateway paths themselves (e.g. IBM Bob's
        # /inference/v1/model/info, /admin/v1/profile) declare origin
        # passthrough prefixes; joining those paths onto the base URL's own
        # path would double or misroot the upstream URL.
        origin_passthrough_url = resolve_origin_passthrough_url(base_url, path)
        url = origin_passthrough_url or build_copilot_upstream_url(
            base_url,
            path,
            openai_compatible=is_openai_compatible_passthrough(provider, request.headers),
        )

        # Preserve query string parameters
        if request.url.query:
            url = f"{url}?{request.url.query}"

        headers = dict(request.headers.items())
        headers.pop("host", None)
        headers.pop("accept-encoding", None)
        client = classify_client(headers)
        tags = extract_tags(headers)
        # PR-A5 (P5-49): strip internal x-headroom-* before forwarding upstream.
        from headroom.proxy.helpers import (
            _strip_internal_headers,
            log_outbound_headers,
            request_with_transient_retry,
        )

        _pre_strip_count_pt = sum(1 for k in headers if k.lower().startswith("x-headroom-"))
        headers = _strip_internal_headers(headers)
        log_outbound_headers(
            forwarder="openai_passthrough",
            stripped_count=_pre_strip_count_pt,
            request_id=None,
        )

        from starlette.requests import ClientDisconnect

        from headroom.proxy.request_limit_policy import COMPRESSION_BODY_MAX_BYTES

        if _upstream_request is None:
            try:
                body = await request.body()
            except ClientDisconnect:
                logger.debug("Client disconnected during body read for passthrough")
                return Response(status_code=204)
        else:
            # Native handlers have already admitted and content-decoded this
            # request. Keep their exact target and bytes, without reprocessing.
            body = _upstream_request.content
            headers = dict(_upstream_request.headers)
            url = str(_upstream_request.url)
            origin_passthrough_url = None

        soft_passthrough = _upstream_request is not None or len(body) > COMPRESSION_BODY_MAX_BYTES
        if soft_passthrough:
            tags["passthrough_reason"] = "request_body_soft_limit"
        if not soft_passthrough:
            # Hermes owns its scoped coding-agent protocols; keep that adapter out of
            # the generic OpenAI passthrough handler.
            from headroom.providers.hermes import compress_scoped_passthrough_body

            optimize_enabled = bool(getattr(getattr(self, "config", None), "optimize", False))
            original_body = body
            body = compress_scoped_passthrough_body(
                path,
                body,
                optimize=optimize_enabled,
                bypass=_headroom_bypass_enabled(request.headers),
            )
            if body is not original_body:
                headers["content-length"] = str(len(body))

        # Opt-in: compress requests that fall through here because their path
        # doesn't match a built-in API route (custom wrapper-proxy paths like
        # `/api/codex-proxy/<key>/v1/responses`). Off by default; only touches
        # OpenAI Responses-shaped bodies (path ends in `/responses`) so we reuse
        # the exact same ContentRouter/Kompress path the native handler runs.
        _pt_config = getattr(self, "config", None)
        if (
            not verbatim
            and not soft_passthrough
            and getattr(_pt_config, "compress_passthrough", False)
            and getattr(_pt_config, "optimize", False)
            and request.method == "POST"
            and path.rstrip("/").endswith("/responses")
            and body
        ):
            compressed = await self._maybe_compress_passthrough_responses(body, client=client)
            if compressed != body:
                body = compressed
                # Body size changed — let httpx recompute Content-Length.
                for _hk in [k for k in headers if k.lower() == "content-length"]:
                    headers.pop(_hk, None)

        headers = await apply_copilot_api_auth(headers, url=url)
        if openai_key_fallback:
            headers = apply_openai_api_key_fallback(
                headers, upstream_url=url, config=getattr(self, "config", None)
            )
        # Cloudflare bot-management challenges our HTTP/2 fingerprint on
        # ChatGPT's sensitive account endpoints (/backend-api/me,
        # /backend-api/accounts/check), returning a 403 challenge page instead
        # of JSON and collapsing the Codex account menu to just "Settings".
        # Those endpoints answer fine over HTTP/1.1, so forward ChatGPT
        # passthrough on the HTTP/1.1 client. Other hosts keep HTTP/2.
        passthrough_client = self.http_client
        if _prefers_http1_passthrough(url):
            passthrough_client = self.http_client_h1 or self.http_client
        try:
            if _upstream_request is None:
                # Retry once on a transient keep-alive close (httpx
                # RemoteProtocolError / "incomplete chunked read"): the upstream
                # closed a pooled connection httpx then reused. A fresh connection
                # succeeds, mirroring what a direct curl call does. See GH #1112.
                response = await request_with_transient_retry(
                    passthrough_client,  # type: ignore[arg-type]
                    method=request.method,
                    url=url,
                    headers=headers,
                    content=body,
                )
            else:
                assert passthrough_client is not None, "http_client must be initialized"
                _upstream_request.headers = httpx.Headers(headers)
                response = await passthrough_client.send(_upstream_request, stream=True)
                if (
                    endpoint_name
                    and provider
                    and response.headers.get("content-type", "")
                    .lower()
                    .startswith("text/event-stream")
                ):
                    return await self._handle_streaming_passthrough(
                        request,
                        base_url,
                        endpoint_name,
                        provider,
                        _upstream_response=response,
                        _model=_model,
                        _start_time=start_time,
                    )
                try:
                    await response.aread()
                finally:
                    await response.aclose()
        except (httpx.ConnectError, httpx.TimeoutException) as e:
            logger.warning(
                "Passthrough request failed before upstream response: %s %s -> %s: %s",
                request.method,
                path,
                _path_for_log(url),
                repr(e),
            )
            from headroom.proxy.tls_diagnostics import describe_upstream_failure_async

            tls_hint = await describe_upstream_failure_async(e, url)
            return Response(
                content=json.dumps(
                    public_errors.openai_error_body(
                        public_errors.classify_or_internal(e),
                        error_type="connection_error",
                        hint=tls_hint,
                    )
                ),
                status_code=gateway_timeout_status(e, 502),
                media_type="application/json",
            )
        except httpx.RemoteProtocolError as e:
            # Persisted across the retry: the upstream really is sending an
            # incomplete response. Return a clear 502 instead of letting the
            # raw protocol error surface as an opaque/unhandled 502.
            logger.warning(
                "Passthrough upstream closed connection without a complete "
                "response after retry: %s %s -> %s: %s",
                request.method,
                path,
                _path_for_log(url),
                e,
            )
            return Response(
                content=json.dumps(
                    {
                        "error": {
                            "type": "upstream_protocol_error",
                            # Full exception detail is logged server-side above;
                            # keep the client-facing message generic so upstream
                            # exception/stack-trace text is not exposed (CodeQL
                            # py/stack-trace-exposure).
                            "message": (
                                "Upstream closed the connection without sending "
                                "a complete response."
                            ),
                        }
                    }
                ),
                status_code=502,
                media_type="application/json",
            )

        # Remove compression headers since httpx already decompressed the response
        response_headers = _sanitize_forwarded_response_headers(response.headers)
        response_content = response.content

        if origin_passthrough_url is not None and response.status_code == 200:
            from headroom.providers.wrap_registry import strip_origin_passthrough_response_keys

            # E.g. Bob's /admin/v1/profile carries region_domain, which bob
            # 2.0.1 uses to rewrite its gateway host away from the proxy while
            # keeping the proxied port — strip declared keys so the tool keeps
            # routing through the configured gateway URL.
            filtered = strip_origin_passthrough_response_keys(base_url, path, response_content)
            if filtered is not None:
                response_content, response_headers = _replaced_json_body(response, filtered)

        if provider == "anthropic" and endpoint_name == "models":
            from headroom.providers.anthropic import sanitize_anthropic_model_metadata

            try:
                payload = response.json()
                sanitized_payload = sanitize_anthropic_model_metadata(payload)
            except (TypeError, ValueError):
                sanitized_payload = None
            if sanitized_payload is not None and sanitized_payload != payload:
                response_content, response_headers = _replaced_json_body(
                    response,
                    json.dumps(sanitized_payload, separators=(",", ":"), ensure_ascii=False).encode(
                        "utf-8"
                    ),
                )

        # Passthrough request: forwarded upstream with no transforms.
        # Still recorded so dashboards see traffic on the passthrough
        # endpoints. When the upstream exposes provider-native usage
        # fields, normalize them so dashboard totals do not collapse to
        # zero for Vertex/Gemini and other pass-through endpoints.
        if endpoint_name and provider:
            latency_ms = (time.time() - start_time) * 1000
            request_id = await self._next_request_id()
            usage: dict[str, int] = {}
            if response.headers.get("content-type", "").lower().startswith("application/json"):
                try:
                    usage = _passthrough_usage_from_json(response.json(), provider)
                except (json.JSONDecodeError, ValueError, TypeError):
                    usage = {}
            input_tokens = usage.get("input_tokens", 0)
            output_tokens = usage.get("output_tokens", 0)
            cache_read_tokens = usage.get("cache_read_input_tokens", 0)
            cache_write_tokens = usage.get("cache_creation_input_tokens", 0)
            uncached_input_tokens = max(0, input_tokens - cache_read_tokens - cache_write_tokens)
            await self._record_request_outcome(
                RequestOutcome(
                    request_id=request_id,
                    provider=provider,
                    model=_model
                    if _model is not None
                    else _passthrough_model_from_path(path, endpoint_name),
                    status_code=response.status_code,
                    original_tokens=input_tokens,
                    optimized_tokens=input_tokens,
                    provider_input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    tokens_saved=0,
                    attempted_input_tokens=0 if soft_passthrough else input_tokens,
                    cache_read_tokens=cache_read_tokens,
                    cache_write_tokens=cache_write_tokens,
                    cache_write_5m_tokens=usage.get("cache_creation_ephemeral_5m_input_tokens", 0),
                    cache_write_1h_tokens=usage.get("cache_creation_ephemeral_1h_input_tokens", 0),
                    uncached_input_tokens=uncached_input_tokens,
                    total_latency_ms=latency_ms,
                    tags=tags,
                    client=client,
                )
            )

        return Response(
            content=response_content,
            status_code=response.status_code,
            headers=response_headers,
        )

    async def _handle_streaming_passthrough(
        self,
        request: Request,
        base_url: str,
        endpoint_name: str,
        provider: str,
        *,
        _upstream_response: httpx.Response | None = None,
        _model: str | None = None,
        _start_time: float | None = None,
    ) -> Response:
        """Stream pass-through responses without buffering the upstream body."""
        from fastapi.responses import Response, StreamingResponse

        start_time = _start_time if _start_time is not None else time.time()
        path = request.url.path
        url = build_copilot_upstream_url(
            base_url,
            path,
            openai_compatible=is_openai_compatible_passthrough(provider, request.headers),
        )
        if request.url.query:
            url = f"{url}?{request.url.query}"

        headers = dict(request.headers.items())
        headers.pop("host", None)
        headers.pop("accept-encoding", None)
        client = classify_client(headers)
        tags = extract_tags(headers)
        if _upstream_response is not None:
            tags["passthrough_reason"] = "request_body_soft_limit"

        from headroom.proxy.helpers import _strip_internal_headers, log_outbound_headers

        _pre_strip_count_pt = sum(1 for k in headers if k.lower().startswith("x-headroom-"))
        headers = _strip_internal_headers(headers)
        log_outbound_headers(
            forwarder="streaming_passthrough",
            stripped_count=_pre_strip_count_pt,
            request_id=None,
        )

        from starlette.requests import ClientDisconnect

        if _upstream_response is None:
            try:
                body = await request.body()
            except ClientDisconnect:
                logger.debug("Client disconnected during body read for streaming passthrough")
                return Response(status_code=204)
            headers = await apply_copilot_api_auth(headers, url=url)
        request_id = await self._next_request_id()
        if provider in {"gemini", "vertex:google"}:
            stream_provider = "gemini"
        elif endpoint_name in {"chat/completions", "responses"}:
            stream_provider = "openai"
        else:
            stream_provider = "anthropic"
        stream_state: dict[str, Any] = {
            "input_tokens": None,
            "output_tokens": None,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_creation_ephemeral_5m_input_tokens": 0,
            "cache_creation_ephemeral_1h_input_tokens": 0,
            "total_bytes": 0,
            "sse_buffer": bytearray(),
            "ttfb_ms": None,
        }

        if _upstream_response is None:
            assert self.http_client is not None, "http_client must be initialized before streaming"
            try:
                upstream_request = self.http_client.build_request(
                    request.method,
                    url,
                    headers=headers,
                    content=body,
                )
                upstream_response = await self.http_client.send(upstream_request, stream=True)
            except (httpx.ConnectError, httpx.TimeoutException) as e:
                logger.warning(
                    "Streaming passthrough failed before upstream response: %s %s -> %s: %s",
                    request.method,
                    path,
                    _path_for_log(url),
                    repr(e),
                )
                from headroom.proxy.tls_diagnostics import describe_upstream_failure_async

                tls_hint = await describe_upstream_failure_async(e, url)
                return Response(
                    content=json.dumps(
                        public_errors.openai_error_body(
                            public_errors.classify_or_internal(e),
                            error_type="connection_error",
                            hint=tls_hint,
                        )
                    ),
                    status_code=gateway_timeout_status(e, 502),
                    media_type="application/json",
                )
        else:
            upstream_response = _upstream_response

        response_headers = _sanitize_forwarded_response_headers(
            upstream_response.headers,
            "transfer-encoding",
            "connection",
        )

        if upstream_response.status_code >= 400:
            try:
                error_content = await upstream_response.aread()
            finally:
                await upstream_response.aclose()
            return Response(
                content=error_content,
                status_code=upstream_response.status_code,
                headers=response_headers,
            )

        def _absorb_usage(usage: dict[str, int] | None) -> None:
            if not usage:
                return
            if "input_tokens" in usage:
                stream_state["input_tokens"] = usage["input_tokens"]
            if "output_tokens" in usage:
                stream_state["output_tokens"] = usage["output_tokens"]
            if "cache_read_input_tokens" in usage:
                stream_state["cache_read_input_tokens"] = usage["cache_read_input_tokens"]
            if "cache_creation_input_tokens" in usage:
                stream_state["cache_creation_input_tokens"] = usage["cache_creation_input_tokens"]
            if "cache_creation_ephemeral_5m_input_tokens" in usage:
                stream_state["cache_creation_ephemeral_5m_input_tokens"] = usage[
                    "cache_creation_ephemeral_5m_input_tokens"
                ]
            if "cache_creation_ephemeral_1h_input_tokens" in usage:
                stream_state["cache_creation_ephemeral_1h_input_tokens"] = usage[
                    "cache_creation_ephemeral_1h_input_tokens"
                ]

        async def generate():
            try:
                async with contextlib.aclosing(upstream_response) as response:
                    async for chunk in response.aiter_bytes():
                        if stream_state["ttfb_ms"] is None:
                            stream_state["ttfb_ms"] = (time.time() - start_time) * 1000
                        stream_state["total_bytes"] += len(chunk)
                        # The shared SSE buffer parser drops oversized
                        # unterminated events instead of keeping a sliding tail.
                        stream_state["sse_buffer"].extend(chunk)

                        _absorb_usage(
                            self._parse_sse_usage_from_buffer(stream_state, stream_provider)
                        )
                        yield chunk
            finally:
                completed_normally = True
                buf = stream_state["sse_buffer"]
                if len(buf) > 0:
                    buf.extend(b"\n\n")
                    # A truncated stream can end inside a multi-byte character;
                    # the strict decoder then raises and would skip the outcome
                    # below. Keep the usage already parsed, drop the unusable
                    # tail, and report the stream as failed.
                    try:
                        _absorb_usage(
                            self._parse_sse_usage_from_buffer(stream_state, stream_provider)
                        )
                    except UnicodeDecodeError:
                        completed_normally = False

                output_tokens = stream_state["output_tokens"] or 0
                cache_read_tokens = stream_state["cache_read_input_tokens"] or 0
                cache_write_tokens = stream_state["cache_creation_input_tokens"] or 0
                # Anthropic-shape SSE usage reports only the uncached tail as
                # input_tokens; the billed total adds the disjoint cache buckets.
                # Gemini's promptTokenCount is already inclusive.
                input_tokens = billed_input_for_provider(
                    stream_provider,
                    stream_state["input_tokens"],
                    cache_read=cache_read_tokens,
                    cache_write=cache_write_tokens,
                )
                uncached_input_tokens = max(
                    0,
                    input_tokens - cache_read_tokens - cache_write_tokens,
                )
                await self._record_request_outcome(
                    RequestOutcome(
                        request_id=request_id,
                        provider=provider,
                        model=_model
                        if _model is not None
                        else _passthrough_model_from_path(path, endpoint_name),
                        original_tokens=input_tokens,
                        optimized_tokens=input_tokens,
                        provider_input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        tokens_saved=0,
                        attempted_input_tokens=0
                        if _upstream_response is not None
                        else input_tokens,
                        cache_read_tokens=cache_read_tokens,
                        cache_write_tokens=cache_write_tokens,
                        cache_write_5m_tokens=stream_state[
                            "cache_creation_ephemeral_5m_input_tokens"
                        ],
                        cache_write_1h_tokens=stream_state[
                            "cache_creation_ephemeral_1h_input_tokens"
                        ],
                        uncached_input_tokens=uncached_input_tokens,
                        total_latency_ms=(time.time() - start_time) * 1000,
                        ttfb_ms=stream_state["ttfb_ms"] or 0,
                        tags=tags,
                        status_code=_stream_outcome_status(
                            upstream_response.status_code, completed_normally
                        ),
                        client=client,
                    )
                )

        media_type = upstream_response.headers.get("content-type") or "text/event-stream"
        return StreamingResponse(
            generate(),
            status_code=upstream_response.status_code,
            headers=response_headers,
            media_type=media_type,
        )
