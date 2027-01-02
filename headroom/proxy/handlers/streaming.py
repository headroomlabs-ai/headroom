"""Streaming handler mixin for HeadroomProxy.

Contains SSE parsing, streaming response generation, and related utilities.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import ssl
import time
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from headroom.proxy.auth_mode import classify_client, supports_mid_turn_coalescing
from headroom.proxy.handlers._debug_dump import write_upstream_error_dump
from headroom.proxy.helpers import (
    RETRYABLE_OVERLOAD_STATUSES,
    RequestWriteTrace,
    _path_for_log,
    apply_openai_api_key_fallback,
    jitter_delay_ms,
    overload_retry_is_futile,
    parse_sse_events_from_byte_buffer,
    retry_after_ms,
)
from headroom.proxy.output_arm_key import remember_response_arm_key
from headroom.proxy.provider_usage import (
    anthropic_cache_ttl_buckets,
    billed_input_for_provider,
    usage_int,
)
from headroom.proxy.sse_byte_buffer_policy import append_bounded_sse_bytes
from headroom.proxy.token_counting import gemini_output_tokens
from headroom.proxy.turn_telemetry import note_cache_attribution

if TYPE_CHECKING:
    from fastapi.responses import Response, StreamingResponse

    from headroom.proxy.savings import ItemMeasure


import httpx

from headroom.copilot_auth import apply_copilot_api_auth
from headroom.log_safety import describe_exception, safe_id
from headroom.proxy import public_errors
from headroom.proxy.memory_scope import (
    InjectedMemory,
    max_frozen_messages_for_injected_memory,
    message_token_counts_for_stripped_snapshot,
    strip_injected_memory_for_snapshot,
)
from headroom.proxy.memory_tool_stream import (
    THINKING_BLOCK_TYPES,
    MemoryToolStreamFilter,
    MemoryToolStreamOverflowError,
    format_receipt,
)
from headroom.proxy.retrieval_stream import RetrievalStreamFilter, retrieval_filter_for
from headroom.proxy.sse_byte_buffer_policy import SSE_EVENT_TERMINATORS
from headroom.proxy.stream_output_tokens import StreamOutputCounter, estimate_output_tokens
from headroom.proxy.upstream_trust import url_host
from headroom.proxy.upstream_watchdog import gateway_timeout_status
from headroom.stream_events import UPSTREAM_ANSWERED
from headroom.utils import format_exception_message

logger = logging.getLogger("headroom.proxy")
STREAM_FAILURE_STATUS = 502
_CACHE_COUNTERS = ("cache_read_input_tokens", "cache_creation_input_tokens")


def _stream_outcome_status(status_code: int, completed_normally: bool) -> int:
    """Keep post-start stream failures out of the success counter."""
    return status_code if completed_normally else STREAM_FAILURE_STATUS


def _note_cache_counters(stream_state: dict[str, Any], usage: dict[str, Any]) -> bool:
    """Record which cache counters an Anthropic usage block reported as ints.

    True once both have been seen across the stream's events: only then can a
    0/0 claim a cold cache. A lone ``cache_read_input_tokens: 0`` or a null
    has no write signal, and stays unknown.
    """
    seen = stream_state.setdefault("cache_counters_seen", set())
    seen.update(
        key
        for key in _CACHE_COUNTERS
        if isinstance(usage.get(key), int) and not isinstance(usage.get(key), bool)
    )
    return seen.issuperset(_CACHE_COUNTERS)


_SSE_EVENT_END = re.compile(b"|".join(map(re.escape, SSE_EVENT_TERMINATORS)))


def _note_cache_use(prefix_tracker: Any, usage: dict[str, Any]) -> None:
    """Tell the tracker about a cache read or write as soon as a reply reports it.

    Not when the turn ends: no later failure can then lose it. ``usage`` holds
    one reply's counters so far; repeating the same ones is not another use.
    """
    read, write = (
        value if isinstance(value := usage.get(key), int) and value > 0 else 0
        for key in _CACHE_COUNTERS
    )
    if read + write > usage.get("cache_use_noted", 0):
        usage["cache_use_noted"] = read + write
        if hasattr(prefix_tracker, "record_cache_activity"):
            prefix_tracker.record_cache_activity(read, write)


def _note_relayed_cache_use(
    prefix_tracker: Any, stream_state: dict[str, Any], usage: dict[str, Any] | None
) -> None:
    """Cache use a translating backend relays as it receives it.

    For the tracker only: the outcome's counts come from the usage sent to the
    client, which repeats or corrects these.
    """
    relayed = {**(usage or {}), "cache_use_noted": stream_state.get("cache_use_noted", 0)}
    _note_cache_use(prefix_tracker, relayed)
    stream_state["cache_use_noted"] = relayed["cache_use_noted"]


def _note_unreported_cache_use(prefix_tracker: Any, stream_state: dict[str, Any]) -> None:
    """For a stream that broke before reporting any cache use: count it from
    when upstream started answering (``answer_started_at``, set only where cache
    use can go unreported until the end)."""
    started = stream_state.get("answer_started_at")
    if (
        started is not None
        and not stream_state.get("cache_use_noted")
        and hasattr(prefix_tracker, "record_cache_activity")
    ):
        prefix_tracker.record_cache_activity(0, 0, at=started)


def _gemini_response_data(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    response = data.get("response")
    return response if isinstance(response, dict) else data


def _gemini_finished_candidates(data: Any) -> set[int]:
    candidates = _gemini_response_data(data).get("candidates")
    finished: set[int] = set()
    if not isinstance(candidates, list):
        return finished
    for position, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            continue
        reason = candidate.get("finishReason")
        index = candidate.get("index", position)
        if (
            isinstance(reason, str)
            and reason.strip()
            and reason != "FINISH_REASON_UNSPECIFIED"
            and isinstance(index, int)
            and not isinstance(index, bool)
            and index >= 0
        ):
            finished.add(index)
    return finished


def _gemini_requested_candidates(body: dict[str, Any]) -> int:
    request = body.get("request")
    request = request if isinstance(request, dict) else body
    config = request.get("generationConfig") or request.get("generation_config")
    if not isinstance(config, dict):
        return 1
    count = config.get("candidateCount", config.get("candidate_count", 1))
    return count if isinstance(count, int) and not isinstance(count, bool) and count > 0 else 1


def _sse_event_outcome(event_name: str | None, data_str: str, dialect: str) -> tuple[bool, bool]:
    """Classify a complete protocol event, never text inside a model delta."""
    try:
        data = json.loads(data_str)
    except (TypeError, ValueError):
        data = None
    event_type = data.get("type") if isinstance(data, dict) else None
    if not isinstance(event_type, str):
        event_type = None
    failed = event_name in {"error", "response.failed"} or event_type in {
        "error",
        "response.failed",
    }
    if isinstance(data, dict) and data.get("error") is not None:
        failed = True
    if dialect == "gemini":
        response = _gemini_response_data(data)
        feedback = response.get("promptFeedback")
        block_reason = feedback.get("blockReason") if isinstance(feedback, dict) else None
        failed = (
            failed
            or response.get("error") is not None
            or (
                isinstance(block_reason, str)
                and bool(block_reason.strip())
                and block_reason != "BLOCK_REASON_UNSPECIFIED"
            )
        )
        terminal = bool(_gemini_finished_candidates(data))
    elif dialect == "anthropic":
        terminal = event_name == "message_stop" or event_type == "message_stop"
    elif dialect == "responses":
        # Incomplete is a normal terminal result (e.g. the output-token limit),
        # unlike response.failed. It still incurred a successful model request.
        terminal = event_name in {"response.completed", "response.incomplete"} or event_type in {
            "response.completed",
            "response.incomplete",
        }
    else:
        terminal = data_str.strip() == "[DONE]"
    return failed, terminal


_ROUND_USAGE_KEYS = (
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)


def _new_round_state(sse_dialect: str) -> dict[str, Any]:
    """Parser state for one server-side continuation round."""
    return {
        "sse_buffer": bytearray(),
        "sse_dialect": sse_dialect,
        "gemini_candidate_count": 1,
        "usage": {},
    }


def _add_round_usage(stream_state: dict[str, Any], round_usage: dict[str, Any]) -> None:
    """Add a server-side continuation round's usage to the turn's totals."""
    for key, value in round_usage.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            # Gemini may report a counter as null; it adds nothing.
            stream_state[key] = (stream_state.get(key) or 0) + value


def _upstream_error_frame(error_bytes: bytes, request_id: str) -> bytes:
    """Render an upstream error response as an Anthropic SSE ``error`` event.

    An Anthropic error envelope is addressed to the caller and passes through
    as is; anything else becomes the generic public error.
    """
    try:
        payload = json.loads(error_bytes)
    except (json.JSONDecodeError, UnicodeDecodeError):
        payload = None
    if not (
        isinstance(payload, dict)
        and payload.get("type") == "error"
        and isinstance(payload.get("error"), dict)
    ):
        payload = public_errors.anthropic_error_body(
            public_errors.INTERNAL_ERROR, request_id=request_id
        )
    return f"event: error\ndata: {json.dumps(payload)}\n\n".encode()


def _sse_dict(value: Any) -> dict[str, Any]:
    """Return an upstream SSE object, or an empty object for a wrong-shaped value."""
    return value if isinstance(value, dict) else {}


class StreamingMixin:
    """Mixin providing streaming response methods for HeadroomProxy."""

    _mid_turn_queues: dict[str, asyncio.Queue] = {}
    _active_streams: set[str] = set()

    def _select_streaming_client(self, url: str) -> httpx.AsyncClient:
        """Select HTTP client for upstream streaming.

        ChatGPT endpoints prefer HTTP/1.1 to avoid Cloudflare bot-management
        challenges and HTTP/2 flow-control window stalls on large turns.
        """
        from headroom.proxy.handlers.openai import prefers_http1_passthrough

        if prefers_http1_passthrough(url):
            return getattr(self, "http_client_h1", None) or self.http_client
        return self.http_client

    @staticmethod
    def _get_session_key(body: dict, session_header: str | None = None) -> str:
        """Return session identity from an explicit header or a body-derived hash.

        The fallback is a coarse, self-contained hash (md5 of
        ``model:system[:500]``) used ONLY to key the mid-turn steering state
        below. It is NOT the same derivation as
        ``prefix_tracker.compute_session_id`` (which json-encodes the full
        leading system-text run) — do not key cross-subsystem state on the
        assumption that the two fallbacks agree.
        """
        if session_header:
            return session_header
        import hashlib

        system = body.get("system", "")
        if isinstance(system, list):
            for block in system:
                if isinstance(block, dict) and block.get("type") == "text":
                    system = block.get("text", "")
                    break
            else:
                system = ""
        system_content = str(system)[:500]
        key = f"{body.get('model', '')}:{system_content}"
        return hashlib.md5(key.encode()).hexdigest()[:16]

    def _queue_mid_turn_message(self, session_key: str, body: dict) -> dict:
        """Queue a mid-turn message and return a 202 response."""
        if session_key not in self._mid_turn_queues:
            self._mid_turn_queues[session_key] = asyncio.Queue()
        self._mid_turn_queues[session_key].put_nowait(body)
        return {"status": 202, "event": "headroom_queued"}

    def _should_queue_mid_turn(self, session_key: str, explicit_session_header: str | None) -> bool:
        """Return True only when a follow-up should be queued as a mid-turn message.

        Mid-turn steering is a private Headroom protocol: a queued message is
        only ever drained back to the client via the custom
        ``headroom_pending_messages`` SSE event, which a standard Anthropic SDK
        does not understand. We therefore only engage it for clients that
        *opt in* by sending an explicit ``x-headroom-session-id`` header.

        Without that header the session identity falls back to
        ``md5(model + system[:500])`` (see ``_get_session_key`` /
        ``prefix_tracker.compute_session_id``). That fallback is intentionally
        coarse and cannot distinguish genuinely concurrent, independent streams
        that happen to share a model + system prompt (e.g. a main conversation
        plus its background/parallel requests). Queuing those as mid-turn
        messages wrongly returns a 202 + JSON body to a caller that issued a
        *streaming* request, whose stream parser then sees an empty (non-SSE)
        stream and fails. So only opt-in (header-bearing) callers get queued.
        """
        return bool(explicit_session_header) and session_key in self._active_streams

    def _cleanup_mid_turn_stream(
        self, session_key: str, *, drain_pending_messages: bool = False
    ) -> list[dict]:
        """Clear active mid-turn state, optionally returning queued messages."""
        self._active_streams.discard(session_key)
        queue = self._mid_turn_queues.pop(session_key, None)
        if not drain_pending_messages or queue is None or queue.empty():
            return []
        pending_messages: list[dict] = []
        while not queue.empty():
            pending_messages.append(queue.get_nowait())
        return pending_messages

    @staticmethod
    def _extract_anthropic_cache_ttl_metrics(usage: dict[str, Any] | None) -> tuple[int, int]:
        """Extract observed Anthropic cache-write TTL bucket usage."""
        return anthropic_cache_ttl_buckets(usage)

    def _parse_sse_usage_from_buffer(
        self, stream_state: dict[str, Any], provider: str
    ) -> dict[str, int] | None:
        """Parse usage from buffered SSE data, handling split chunks.

        Processes complete SSE events (terminated by ``\\n\\n``) from the
        bytes buffer and removes them from the buffer. Incomplete events
        are kept in the buffer for the next chunk.

        PR-A8 / P1-8: ``stream_state["sse_buffer"]`` is a ``bytearray``
        (not ``str``); event boundaries are found in bytes so a multi-byte
        UTF-8 character split across TCP reads is preserved intact. Each
        complete event is decoded as UTF-8 only AFTER the boundary is
        located. Invalid UTF-8 in a *complete* event raises (operator-
        visible diagnostic, not silent corruption).
        """
        from headroom.proxy.helpers import MAX_SSE_BUFFER_SIZE, parse_sse_events_from_byte_buffer
        from headroom.proxy.sse_byte_buffer_policy import MAX_SSE_EVENT_SIZE

        buffer = stream_state["sse_buffer"]
        usage_found: dict[str, int] = {}

        # Process complete SSE events (separated by double newlines).
        # ``parse_sse_events_from_byte_buffer`` mutates ``buffer`` in
        # place, leaving partial-event tail bytes for the next chunk —
        # since ``buffer`` is the same ``bytearray`` object held by
        # ``stream_state``, no reassignment is needed.
        scan_state = stream_state.get("sse_scan_state")
        if not isinstance(scan_state, dict):
            scan_state = {}
            stream_state["sse_scan_state"] = scan_state
        events = parse_sse_events_from_byte_buffer(
            buffer,
            scan_state,
            max_event_size=min(MAX_SSE_BUFFER_SIZE, MAX_SSE_EVENT_SIZE),
        )
        for _event_name, data_str in events:
            failed, terminal = _sse_event_outcome(
                _event_name,
                data_str,
                stream_state.get(
                    "sse_dialect",
                    provider if provider in {"anthropic", "gemini"} else "chat",
                ),
            )
            if failed and not stream_state.get("sse_event_seen"):
                stream_state.pop("answer_started_at", None)  # refused, not answered
            stream_state["sse_event_seen"] = True
            stream_state["stream_failed"] = stream_state.get("stream_failed", False) or failed
            stream_state["stream_terminal"] = stream_state.get("stream_terminal", False) or terminal
            if not data_str or data_str == "[DONE]":
                continue

            try:
                data = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict):
                continue

            output_counter = stream_state.get("output_counter")
            if output_counter is not None:
                output_counter.add(data)

            if provider == "gemini":
                finished = stream_state.setdefault("gemini_finished_candidates", set())
                finished.update(_gemini_finished_candidates(data))
                expected = stream_state.get("gemini_candidate_count", 1)
                stream_state["stream_terminal"] = set(range(expected)).issubset(finished)

            if provider == "anthropic":
                event_type = data.get("type", "")
                if event_type == "message_start":
                    msg_usage = _sse_dict(_sse_dict(data.get("message")).get("usage"))
                    if msg_usage:
                        # Absent stays absent: the finalizer falls back to the
                        # tokenizer derivation only when input_tokens is None.
                        if "input_tokens" in msg_usage:
                            usage_found["input_tokens"] = msg_usage["input_tokens"]
                        usage_found["cache_read_input_tokens"] = msg_usage.get(
                            "cache_read_input_tokens", 0
                        )
                        usage_found["cache_creation_input_tokens"] = msg_usage.get(
                            "cache_creation_input_tokens", 0
                        )
                        # The zeros above are defaults; record whether the
                        # upstream actually reported both cache counters.
                        if _note_cache_counters(stream_state, msg_usage):
                            usage_found["cache_usage_reported"] = 1
                        cache_write_5m, cache_write_1h = self._extract_anthropic_cache_ttl_metrics(
                            msg_usage
                        )
                        usage_found["cache_creation_ephemeral_5m_input_tokens"] = cache_write_5m
                        usage_found["cache_creation_ephemeral_1h_input_tokens"] = cache_write_1h
                        logger.debug(
                            f"[CACHE] Anthropic usage: input={usage_found.get('input_tokens')}, "
                            f"cache_read={usage_found.get('cache_read_input_tokens')}, "
                            f"cache_write={usage_found.get('cache_creation_input_tokens')}"
                        )
                elif event_type == "message_delta":
                    delta_usage = _sse_dict(data.get("usage"))
                    if delta_usage:
                        usage_found["output_tokens"] = delta_usage.get("output_tokens", 0)
                        # Usage here is cumulative. Some Anthropic-compatible
                        # upstreams (Fireworks) send zeros in message_start and
                        # the real input and cache counts only here; without
                        # them the prefix tracker sees no cache and freezes
                        # nothing.
                        for key in (
                            "input_tokens",
                            "cache_read_input_tokens",
                            "cache_creation_input_tokens",
                        ):
                            value = usage_int(delta_usage.get(key))
                            if value > usage_int(usage_found.get(key)):
                                usage_found[key] = value
                        # Counts reported only here still say whether the
                        # cache was cold.
                        if _note_cache_counters(stream_state, delta_usage):
                            usage_found["cache_usage_reported"] = 1
                        # Their TTL split too, or one-hour writes price as five-minute.
                        delta_5m, delta_1h = self._extract_anthropic_cache_ttl_metrics(delta_usage)
                        for key, value in (
                            ("cache_creation_ephemeral_5m_input_tokens", delta_5m),
                            ("cache_creation_ephemeral_1h_input_tokens", delta_1h),
                        ):
                            if value > usage_int(usage_found.get(key)):
                                usage_found[key] = value

            elif provider == "openai":
                response = data.get("response")
                if isinstance(response, dict) and isinstance(response.get("id"), str):
                    # Responses ``response.*`` events: the id a next turn's
                    # ``previous_response_id`` names.
                    stream_state["response_id"] = response["id"]
                chunk_usage = data.get("usage")
                if not isinstance(chunk_usage, dict) and isinstance(response, dict):
                    chunk_usage = response.get("usage")
                if isinstance(chunk_usage, dict):
                    # Chat Completions streams report prompt/completion tokens.
                    # Responses streams report input/output tokens under
                    # response.usage on response.completed.
                    input_tokens = chunk_usage.get("prompt_tokens")
                    if input_tokens is None:
                        input_tokens = chunk_usage.get("input_tokens")
                    output_tokens = chunk_usage.get("completion_tokens")
                    if output_tokens is None:
                        output_tokens = chunk_usage.get("output_tokens")
                    # Only report fields this frame actually carries: an
                    # absent counter must leave the caller's last known
                    # value alone, while an explicit zero replaces it.
                    if input_tokens is not None:
                        usage_found["input_tokens"] = usage_int(input_tokens)
                    if output_tokens is not None:
                        usage_found["output_tokens"] = usage_int(output_tokens)
                    details = (
                        chunk_usage.get("prompt_tokens_details")
                        or chunk_usage.get("input_tokens_details")
                        or {}
                    )
                    if isinstance(details, dict):
                        if details.get("cached_tokens") is not None:
                            usage_found["cache_read_input_tokens"] = usage_int(
                                details["cached_tokens"]
                            )
                        # Responses reports billed cache writes itself; the
                        # Anthropic-shape key routes them down the real-write
                        # branch instead of inferring them from uncached.
                        if details.get("cache_write_tokens") is not None:
                            usage_found["cache_creation_input_tokens"] = usage_int(
                                details.get("cache_write_tokens")
                            )

            elif provider == "gemini":
                usage_meta = _sse_dict(data.get("usageMetadata"))
                if usage_meta:
                    usage_found["input_tokens"] = usage_meta.get("promptTokenCount", 0)
                    usage_found["output_tokens"] = gemini_output_tokens(usage_meta)
                    usage_found["cache_read_input_tokens"] = usage_meta.get(
                        "cachedContentTokenCount", 0
                    )

        return usage_found if usage_found else None

    def _parse_sse_to_response(
        self,
        sse_data: str,
        provider: str,
        *,
        require_complete: bool = False,
    ) -> dict[str, Any] | None:
        """Parse SSE data to reconstruct the API response JSON.

        Args:
            sse_data: Raw SSE data string. Must already be UTF-8 decoded
                from a complete-events bytes buffer (see
                ``parse_sse_events_from_byte_buffer``).
            provider: Provider type for parsing.
            require_complete: Reject anything short of a whole, replayable
                message — see the strictness note below. Off by default so
                streaming callers keep the lenient reconstruction they were
                written against.

        Returns:
            Reconstructed response dict or None if parsing fails.

        PR-A8 / P1-9: handles all Anthropic delta types per guide §5.1:
        ``text_delta``, ``input_json_delta``, ``thinking_delta``,
        ``signature_delta``, ``citations_delta``. Also preserves
        ``redacted_thinking.data`` and accumulates citations as a list.

        Permissive mode answers with whatever blocks it managed to
        accumulate. That is right for a streaming caller salvaging a
        partial stream, and wrong for #3130, where the reconstruction is
        handed to the client *as* the turn: a truncated stream would become
        a successful — and silently short — message, and an ``error`` event
        would vanish behind an HTTP 200. ``require_complete`` demands
        ``message_start``, a terminal ``message_stop``, every opened block
        closed, no ``error`` event, and no delta type this reconstructor
        cannot replay; anything else returns None so the caller can fail
        loudly instead.
        """
        if provider == "anthropic":
            # Keep the complete wire envelope alongside the mutable message
            # view. Callers that need to render a changed response own this
            # envelope in their request-local flow; never attach it to this
            # shared handler instance.
            from headroom.proxy.anthropic_wire import AnthropicSSEEnvelope

            envelope = AnthropicSSEEnvelope.parse(sse_data.encode("utf-8"))
            if require_complete and not envelope.is_message_reconstructable():
                return None
            return (
                envelope.message
                if envelope.message.get("content") or envelope.saw_message_start
                else None
            )

    def _response_to_sse(self, response: dict[str, Any], provider: str) -> list[bytes]:
        """Convert a response dictionary back to provider SSE frames."""

        if provider != "anthropic":
            return []

        from headroom.proxy.anthropic_wire import render_anthropic_sse_response

        return render_anthropic_sse_response(response)

    def _absorb_round_chunk(self, round_state: dict[str, Any], chunk: bytes, provider: str) -> None:
        """Read a continuation round's usage as it streams, whatever its length."""
        round_state["sse_buffer"].extend(chunk)
        round_state["usage"].update(self._parse_sse_usage_from_buffer(round_state, provider) or {})

    async def _continue_memory_tool_stream(
        self,
        memory_filter: MemoryToolStreamFilter,
        response: dict[str, Any] | None,
        *,
        url: str,
        outbound_headers: dict[str, str],
        outbound_bytes: bytes,
        memory_user_id: str | None,
        memory_request_ctx: Any | None,
        server_memory_tool_names: frozenset[str],
        stream_state: dict[str, Any],
        request_id: str,
        serve_retrieval: bool = False,
        hold_client_calls: bool = True,
        history: Any = None,
        prefix_tracker: Any = None,
    ) -> AsyncIterator[bytes]:
        """Execute withheld proxy tool calls and stream continuation rounds.

        ``memory_filter`` has forwarded one upstream round to the client minus
        the proxy-owned tool calls and the message tail. When the round
        stopped on proxy tool calls alone, run them, send the results upstream
        as the next turn, and stream that round's blocks into the same client
        message. Otherwise end the client message. A round that also called a
        client tool still has its memory calls executed, but the turn goes back
        to the client, which cannot carry the memory results.

        With ``serve_retrieval``, ``headroom_retrieve`` is a proxy tool too: the
        client never declared it, so a call that reached it would fail (#3587).
        The filter then holds client tool calls until the round ends, and a
        round that retrieved alongside a client tool is continued without the
        unrun client calls, for the model to re-issue with the content in
        hand. That is what the buffered path does with the same round.
        ``hold_client_calls`` False streams client tool calls live, for a turn
        that carries nothing to retrieve: a retrieval beside one is then dropped.
        ``history`` is the client's original messages, which retrieval
        falls back to when the store misses.
        """
        from headroom.ccr.tool_injection import CCR_TOOL_NAME
        from headroom.proxy.helpers import MAX_SSE_BUFFER_SIZE

        try:
            base_body = json.loads(outbound_bytes)
        except (json.JSONDecodeError, UnicodeDecodeError):
            base_body = None
        messages = base_body.get("messages") if isinstance(base_body, dict) else None
        if not isinstance(messages, list):
            messages = None
        headers = {k: v for k, v in outbound_headers.items() if k.lower() != "content-length"}
        proxy_tool_names = server_memory_tool_names | (
            frozenset({CCR_TOOL_NAME}) if serve_retrieval else frozenset()
        )

        def is_proxy_call(block: Any) -> bool:
            return (
                isinstance(block, dict)
                and block.get("type") == "tool_use"
                and block.get("name") in proxy_tool_names
            )

        def is_client_call(block: Any) -> bool:
            return (
                isinstance(block, dict)
                and block.get("type") == "tool_use"
                and not is_proxy_call(block)
            )

        def is_thinking(block: Any) -> bool:
            return isinstance(block, dict) and block.get("type") in THINKING_BLOCK_TYPES

        rounds = 0
        # What the client received across rounds; the prefix tracker must see
        # this, not round one, because it is what the client sends back.
        visible_content: list[Any] = []

        def record_visible(
            round_response: dict[str, Any] | None,
            round_content: list[Any],
            *,
            dropped_client_calls: bool,
        ) -> None:
            if round_response is None:
                return
            visible_content.extend(
                block
                for block in round_content
                if not is_proxy_call(block)
                and not (dropped_client_calls and is_client_call(block))
                and not (rounds and is_thinking(block))
            )
            stream_state["memory_client_message"] = {
                **round_response,
                "content": list(visible_content),
            }

        # Usage of rounds whose message_delta the client never receives.
        prior_usage: dict[str, int] = {}
        # Hidden calls the proxy ran this turn and their results, across every
        # round, for the client-visible receipt (GH #4888).
        ran_calls: list[dict[str, Any]] = []
        ran_results: list[dict[str, Any]] = []

        def _receipt_text() -> str | None:
            """One line naming this turn's hidden calls, or None when off/empty."""
            if getattr(self.config, "memory_tool_receipts", "text") != "text":
                return None
            return format_receipt(ran_calls, ran_results)

        def _receipt_and_close() -> list[bytes]:
            """Client-bound receipt block (when any) followed by the held tail.

            Held blocks are released first: they are what the client saw
            before the receipt, and the index the receipt takes must come
            after theirs. The recorded client message already holds them (it
            is built from the parsed round, not from what was streamed), so
            releasing first keeps the client's block order identical to the
            history the prefix tracker compares it against.
            """
            frames: list[bytes] = memory_filter.release_held()
            text = _receipt_text()
            if text:
                frames.extend(memory_filter.receipt_frames(text))
                # Keep the proxy's own view of the client message in step:
                # the prefix tracker compares it against what the client
                # sends back on the next turn.
                client_message = stream_state.get("memory_client_message")
                if isinstance(client_message, dict):
                    client_message["content"] = [
                        *(client_message.get("content") or []),
                        {"type": "text", "text": text},
                    ]
            frames.extend(memory_filter.closing_frames(prior_usage=prior_usage))
            return frames

        while True:
            content: list[Any] = []
            if response is not None:
                round_content = response.get("content")
                content = round_content if isinstance(round_content, list) else []

            if not memory_filter.hid_tool_calls:
                record_visible(response, content, dropped_client_calls=False)
                for frame in _receipt_and_close():
                    yield frame
                return

            # Run the calls the filter recorded, so they are not lost when the
            # round could not be reconstructed. Only the proxy's own calls: a
            # memory-named tool the client declared is the client's to run.
            hidden_calls = memory_filter.hidden_calls()
            memory_calls = [c for c in hidden_calls if c.get("name") in server_memory_tool_names]
            retrieval_calls = [
                c for c in hidden_calls if serve_retrieval and c.get("name") == CCR_TOOL_NAME
            ]
            tool_results: list[dict[str, Any]] = []
            if memory_calls and memory_user_id is not None and self.memory_handler is not None:
                tool_results = await self.memory_handler.handle_memory_tool_calls(
                    {"content": memory_calls},
                    memory_user_id,
                    "anthropic",
                    request_context=memory_request_ctx,
                    tool_names=server_memory_tool_names,
                )
                logger.info(
                    f"[{request_id}] Memory: Executed {len(tool_results)}/"
                    f"{len(memory_calls)} proxy-handled tool call(s) "
                    "withheld from the SSE stream"
                )
            ccr_handler = getattr(self, "ccr_response_handler", None)
            if retrieval_calls and ccr_handler is not None:
                # Off the event loop: a store miss hashes the request's history.
                retrieval_results = await asyncio.to_thread(
                    ccr_handler.serve_withheld_retrievals,
                    retrieval_calls,
                    history=history,
                    client_calls=sum(1 for block in content if is_client_call(block)),
                )
                tool_results = [*tool_results, *retrieval_results]
                logger.info(
                    f"[{request_id}] CCR: Served {len(retrieval_results)}/"
                    f"{len(retrieval_calls)} headroom_retrieve call(s) withheld from "
                    "the SSE stream"
                )
            ran_calls.extend(memory_calls)
            ran_results.extend(tool_results)

            replayable = response is not None and len(tool_results) == sum(
                1 for block in content if is_proxy_call(block)
            )
            # Unrun client calls can be dropped only while the client has not
            # seen them, and only for a retrieval: memory results alone do not
            # give the model a reason to decide again.
            drop_client_calls = bool(retrieval_calls) and memory_filter.holds_client_tool_use
            can_continue = (
                memory_filter.stop_reason == "tool_use"
                and not memory_filter.visible_tool_use
                and (drop_client_calls or not memory_filter.holds_client_tool_use)
                and messages is not None
                and replayable
                and rounds < self._MEMORY_CONTINUATION_MAX_ROUNDS
            )
            if not can_continue:
                if memory_filter.visible_tool_use or memory_filter.holds_client_tool_use:
                    logger.info(
                        f"[{request_id}] Memory: Round also called a client tool; "
                        "returning the turn to the client"
                    )
                elif rounds >= self._MEMORY_CONTINUATION_MAX_ROUNDS:
                    logger.warning(
                        f"[{request_id}] Memory: Stopped after {rounds} continuation "
                        "round(s) that only called proxy tools"
                    )
                elif not replayable:
                    logger.warning(
                        f"[{request_id}] Memory: Could not rebuild the round for a "
                        "continuation; ending the turn after running its proxy calls"
                    )
                record_visible(response, content, dropped_client_calls=False)
                for frame in _receipt_and_close():
                    yield frame
                return

            assert response is not None and messages is not None and isinstance(base_body, dict)
            record_visible(response, content, dropped_client_calls=drop_client_calls)
            # Blocks held after the first tool call (rarely any but the calls
            # themselves) still belong to the client's message.
            for frame in memory_filter.release_held(drop_tool_use=drop_client_calls):
                yield frame
            if drop_client_calls:
                logger.info(
                    f"[{request_id}] CCR: Round called headroom_retrieve alongside a "
                    "client tool; serving the retrieval and dropping the unrun client "
                    "call(s) for the model to re-issue"
                )
                content = [block for block in content if not is_client_call(block)]
            round_usage = response.get("usage")
            if isinstance(round_usage, dict):
                for key in _ROUND_USAGE_KEYS:
                    if isinstance(value := round_usage.get(key), int):
                        prior_usage[key] = prior_usage.get(key, 0) + value
            messages = [
                *messages,
                {"role": "assistant", "content": content},
                {"role": "user", "content": tool_results},
            ]
            continuation_bytes = json.dumps({**base_body, "messages": messages}).encode("utf-8")
            assert self.http_client is not None
            continuation_client = self._select_streaming_client(url)
            continuation_request = continuation_client.build_request(
                "POST", url, content=continuation_bytes, headers=headers
            )
            continuation = await continuation_client.send(continuation_request, stream=True)
            rounds += 1
            stream_state["continuation_rounds"] = rounds
            async with contextlib.aclosing(continuation) as upstream:
                if upstream.status_code >= 400:
                    error_bytes = await upstream.aread()
                    logger.warning(
                        f"[{request_id}] Memory: Continuation round {rounds} failed "
                        f"with upstream status {upstream.status_code}"
                    )
                    yield _upstream_error_frame(error_bytes, request_id)
                    return
                memory_filter = MemoryToolStreamFilter(
                    proxy_tool_names,
                    index_offset=memory_filter.next_index,
                    forward_message_start=False,
                    hold_tool_use=serve_retrieval and hold_client_calls,
                    hide_thinking=True,
                )
                # Same cap as the first round's buffer; past it the round is
                # still streamed, just not rebuilt for a further continuation.
                round_bytes: bytearray | None = bytearray()
                round_usage_state: dict[str, Any] = {"sse_buffer": bytearray()}
                round_state = _new_round_state("anthropic")
                async for chunk in upstream.aiter_bytes():
                    self._note_sse_cache_use(prefix_tracker, round_usage_state, chunk)
                    if round_bytes is not None:
                        round_bytes.extend(chunk)
                        if len(round_bytes) > MAX_SSE_BUFFER_SIZE:
                            logger.warning(
                                f"[{request_id}] Memory: Continuation round {rounds} "
                                "exceeded the SSE buffer cap"
                            )
                            round_bytes = None
                    for frame in memory_filter.feed(chunk):
                        yield frame
                    self._absorb_round_chunk(round_state, chunk, "anthropic")
            response = (
                self._parse_sse_to_response(round_bytes.decode("utf-8"), "anthropic")
                if round_bytes is not None
                else None
            )
            _add_round_usage(stream_state, round_state["usage"])
            logger.info(f"[{request_id}] Memory: Continuation round {rounds} streamed")

    def _note_sse_cache_use(
        self, prefix_tracker: Any, usage_state: dict[str, Any], chunk: bytes
    ) -> None:
        """:func:`_note_cache_use` for an Anthropic event stream, up to its first report."""
        if usage_state.get("cache_use_noted"):
            return
        # One event at a time: the parser searches all it holds for every event,
        # and a chunk can be a whole reply.
        start = 0
        while start < len(chunk) and not usage_state.get("cache_use_noted"):
            match = _SSE_EVENT_END.search(chunk, start)
            end = match.end() if match else len(chunk)
            usage_state["sse_buffer"].extend(chunk[start:end])
            start = end
            with contextlib.suppress(Exception):  # malformed: the turn's own parse reports it
                usage = self._parse_sse_usage_from_buffer(usage_state, "anthropic")
                usage_state.update(usage or {})
            _note_cache_use(prefix_tracker, usage_state)

    _MEMORY_CONTINUATION_MAX_ROUNDS = 4

    async def _continue_retrieval_stream(
        self,
        retrieval_filter: RetrievalStreamFilter,
        *,
        url: str,
        outbound_headers: dict[str, str],
        outbound_bytes: bytes,
        provider: str,
        stream_state: dict[str, Any],
        request_id: str,
        history: Any = None,
        prefix_tracker: Any = None,
    ) -> AsyncIterator[bytes]:
        """Serve withheld ``headroom_retrieve`` calls and stream continuation rounds.

        ``retrieval_filter`` has forwarded one chat, Responses or Gemini round
        to the client minus the retrieval calls, anything after a client tool
        call, and the closing frames. While a round ends on retrievals, answer
        them from the CCR store, send the round and the answers upstream as the
        next streaming request, and forward that round into the same client
        answer. Then close with the last round's closing frames, carrying the
        usage of every round. ``history`` (the client's original messages,
        or its request bytes) is what retrieval falls back to on a store miss.
        """
        from headroom.proxy.retrieval_stream import add_counts

        try:
            body = json.loads(outbound_bytes)
        except (json.JSONDecodeError, UnicodeDecodeError):
            body = None
        headers = {k: v for k, v in outbound_headers.items() if k.lower() != "content-length"}
        ccr_handler = getattr(self, "ccr_response_handler", None)
        max_rounds = getattr(getattr(ccr_handler, "config", None), "max_retrieval_rounds", 0)
        prior_usage: dict[str, Any] = {}
        rounds = 0
        while True:
            calls = retrieval_filter.retrieval_calls()
            results = None
            if (
                calls
                and retrieval_filter.completed
                and ccr_handler is not None
                and rounds < max_rounds
            ):
                if isinstance(history, (bytes, bytearray)):
                    history = await asyncio.to_thread(json.loads, history)
                # Off the event loop: the store may be remote, and a miss hashes
                # the request's history.
                results = await asyncio.to_thread(
                    ccr_handler.serve_retrieval_calls,
                    calls,
                    retrieval_filter.provider,
                    history=history,
                    client_calls=retrieval_filter.client_call_count,
                )
            next_body = (
                retrieval_filter.continuation_body(body, results)
                if results is not None and isinstance(body, dict)
                else None
            )
            if next_body is None:
                if calls:
                    logger.warning(
                        f"[{request_id}] CCR: ending the stream with {len(calls)} "
                        f"headroom_retrieve call(s) unanswered after {rounds} round(s)"
                    )
                if (
                    calls
                    and retrieval_filter.completed
                    and not retrieval_filter.delivers_without_retrieval
                ):
                    # The round ended on retrievals alone: closing it as a
                    # normal finish would report a turn with no answer as a
                    # success. A round that also calls a client tool still
                    # delivers that call below.
                    yield retrieval_filter.error_frame(
                        f"{len(calls)} CCR retrieval call(s) left unanswered after "
                        f"{rounds} continuation round(s) (ccr_max_retrieval_rounds="
                        f"{max_rounds}); retry the request or raise the limit"
                    )
                    return
                for frame in retrieval_filter.closing_frames(prior_usage=prior_usage):
                    yield frame
                return
            logger.info(
                f"[{request_id}] CCR: Served {len(calls)} headroom_retrieve call(s) "
                f"withheld from the {stream_state['sse_dialect']} stream"
            )
            for frame in retrieval_filter.release_held(drop_client_calls=True):
                yield frame
            if retrieval_filter.usage:
                prior_usage = add_counts(prior_usage, retrieval_filter.usage)
            body = next_body
            assert self.http_client is not None
            client = self._select_streaming_client(url)
            continuation = await client.send(
                client.build_request("POST", url, content=json.dumps(body), headers=headers),
                stream=True,
            )
            rounds += 1
            retrieval_filter = retrieval_filter.next_round()
            round_state = _new_round_state(stream_state["sse_dialect"])
            async with contextlib.aclosing(continuation) as upstream:
                if upstream.status_code >= 400:
                    await upstream.aread()
                    logger.warning(
                        f"[{request_id}] CCR: continuation round {rounds} failed "
                        f"with upstream status {upstream.status_code}"
                    )
                    yield retrieval_filter.error_frame(
                        f"Upstream continuation failed with status {upstream.status_code}"
                    )
                    return
                async for chunk in upstream.aiter_bytes():
                    # Read first, as for round one: a client may hang up at the
                    # yield. A malformed chunk still reaches it before the raise.
                    parse_error: Exception | None = None
                    try:
                        self._absorb_round_chunk(round_state, chunk, provider)
                    except Exception as e:
                        parse_error = e
                    _note_cache_use(prefix_tracker, round_state["usage"])
                    for frame in retrieval_filter.feed(chunk):
                        yield frame
                    if parse_error is not None:
                        raise parse_error
            _add_round_usage(stream_state, round_state["usage"])
            if round_state.get("response_id"):
                # The client's response.completed names this round's id.
                stream_state["response_id"] = round_state["response_id"]
            logger.info(f"[{request_id}] CCR: continuation round {rounds} streamed")

    def _record_ccr_feedback_from_response(
        self, response: dict, provider: str, request_id: str
    ) -> None:
        """Extract headroom_retrieve tool calls from a response and record feedback.

        This closes the TOIN feedback loop for streaming responses where
        the proxy can't intercept and handle retrieval calls inline.
        """
        from headroom.cache.compression_store import get_compression_store

        content = response.get("content", [])
        if not isinstance(content, list):
            return

        store = get_compression_store()

        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") != "tool_use":
                continue
            if block.get("name") != "headroom_retrieve":
                continue

            input_data = block.get("input", {})
            hash_key = input_data.get("hash")

            # The payload is parsed straight from model output, so `hash` may be
            # missing or a non-string (e.g. {"hash": 123}). Skip anything that
            # isn't a usable string rather than letting `.lower()` raise.
            if not isinstance(hash_key, str) or not hash_key:
                continue

            # The store keys every entry by a lowercase hash (see
            # compression_store: sha256 hexdigest / explicit_hash.lower()), so a
            # model that echoes the marker hash uppercase would miss the lookup
            # and the retrieval feedback would never reach TOIN. Normalise here,
            # matching parse_tool_call.
            hash_key = hash_key.lower()

            logger.info(f"[{request_id}] CCR Feedback: Recording retrieval hash={hash_key[:8]}...")

            # Call store.retrieve() for the side effect of triggering the
            # feedback chain: _log_retrieval -> process_pending_feedback
            # -> toin.record_retrieval(). We discard the returned content.
            try:
                store.retrieve(hash_key)
            except Exception as e:
                logger.debug(f"[{request_id}] CCR Feedback recording failed: {e}")

    def _record_ccr_feedback_from_openai_sse(self, full_sse_data: str, request_id: str) -> None:
        """Record headroom_retrieve feedback from OpenAI Chat Completions SSE.

        OpenAI streams tool_calls incrementally via
        ``choices[0].delta.tool_calls[*].function.arguments`` (chunked
        JSON string). We accumulate per-call-index and finalize on
        stream completion. The accumulator records each completed
        ``headroom_retrieve`` invocation as a no-op store call for the
        TOIN feedback side effect (matches the Anthropic streaming
        feedback path).
        """
        from headroom.cache.compression_store import get_compression_store

        # tool_call_index -> {"name": str, "args_buf": str}
        tool_calls: dict[int, dict[str, str]] = {}

        for raw_line in full_sse_data.split("\n"):
            line = raw_line.strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if not payload or payload == "[DONE]":
                continue
            try:
                data = json.loads(payload)
            except (json.JSONDecodeError, ValueError):
                continue
            if not isinstance(data, dict):
                continue

            choices = data.get("choices") or []
            if not choices:
                continue
            delta = (choices[0] or {}).get("delta") or {}
            for tc in delta.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                idx = tc.get("index", 0)
                fn = tc.get("function") or {}
                slot = tool_calls.setdefault(idx, {"name": "", "args_buf": ""})
                fn_name = fn.get("name")
                if fn_name:
                    slot["name"] = fn_name
                fn_args = fn.get("arguments")
                if fn_args:
                    slot["args_buf"] = slot["args_buf"] + fn_args

        if not tool_calls:
            return

        store = get_compression_store()
        for slot in tool_calls.values():
            if slot["name"] != "headroom_retrieve":
                continue
            try:
                input_data = json.loads(slot["args_buf"]) if slot["args_buf"] else {}
            except (json.JSONDecodeError, ValueError):
                continue
            if not isinstance(input_data, dict):
                continue
            hash_key = input_data.get("hash")
            # Skip a missing or non-string hash (malformed model output) instead
            # of raising in `.lower()`.
            if not isinstance(hash_key, str) or not hash_key:
                continue

            # Normalise to the store's lowercase key form (see
            # _record_ccr_feedback_from_response).
            hash_key = hash_key.lower()

            logger.info(
                f"[{request_id}] CCR Feedback (openai stream): Recording retrieval "
                f"hash={hash_key[:8]}..."
            )
            try:
                store.retrieve(hash_key)
            except Exception as e:
                logger.debug(f"[{request_id}] CCR Feedback (openai stream) failed: {e}")

    async def _finalize_stream_response(
        self,
        *,
        body: dict,
        provider: str,
        outcome_provider: str | None = None,
        model: str,
        request_id: str,
        original_tokens: int,
        optimized_tokens: int,
        tokens_saved: int,
        transforms_applied: list[str],
        optimization_latency: float,
        stream_state: dict[str, Any],
        start_time: float,
        tags: dict[str, str] | None = None,
        pipeline_timing: dict[str, float] | None = None,
        prefix_tracker: Any | None = None,
        original_messages: list[dict] | None = None,
        injected_memory_text: InjectedMemory | str | None = None,
        full_sse_data: str = "",
        full_sse_truncated: bool = False,
        parsed_response: dict[str, Any] | None = None,
        client: str | None = None,
        waste_signals: dict[str, int] | None = None,
        status_code: int = 200,
        # Set only by paths whose ``tokens_saved`` is the CONVERSATION's
        # running total rather than this turn's: every handler that receives
        # the whole transcript each turn. See ``conversation_savings``.
        conversation_key: str | None = None,
        conversation_tokens_saved: int | None = None,
        subscription_tracking: bool = False,
        savings_measure: ItemMeasure | None = None,
        # Whether deferred tools key the provider cache on this route (see
        # RequestKeyFingerprint.deferred_tools_keyed); Anthropic only.
        deferred_tools_keyed: bool = False,
    ) -> None:
        from headroom.proxy.outcome import RequestOutcome

        outcome_provider = outcome_provider or provider
        total_latency = (time.time() - start_time) * 1000

        # Per-chunk SSE parsing only flushes events terminated by ``\n\n``.
        # When upstream truncates mid-event (client disconnect, network
        # drop, connection reset), the residual bytes are not a complete
        # SSE event. Do not append a synthetic terminator here: doing so
        # turns a partial UTF-8 sequence or partial event into input for
        # the strict decoder and can raise while finalizing the stream.
        # Complete usage events have already been parsed in the read loop;
        # discard the incomplete tail instead of treating it as authoritative.
        sse_buffer = stream_state.get("sse_buffer")
        if isinstance(sse_buffer, bytearray) and len(sse_buffer) > 0:
            sse_buffer.clear()

        output_tokens = stream_state["output_tokens"]
        output_tokens_source = "provider"
        if output_tokens is None:
            # No usage chunk from the upstream. Count the stream's OWN TEXT
            # rather than dividing the raw wire by a constant: `total_bytes`
            # includes every `data:` prefix, JSON envelope and framing newline,
            # so its error tracked how chattily the answer was chunked instead
            # of how long the answer was. Falls back to the byte heuristic only
            # when no text could be recovered at all.
            # Counted per event as the stream arrived, never from
            # ``full_sse_data``, which is cut at the buffer cap.
            output_tokens, output_tokens_source = estimate_output_tokens(
                stream_state.get("output_counter") or StreamOutputCounter(),
                events_dropped=bool(
                    stream_state.get("sse_scan_state", {}).get("oversized_events_dropped")
                ),
                total_bytes=stream_state["total_bytes"],
                # The provider body as sent, so a turn stopped by its output
                # ceiling can be counted exactly instead of estimated. Matters
                # most for a tool call truncated mid-arguments, whose dropped
                # JSON leaves almost no text to count.
                body=body,
            )
            # Name the actual basis. The old message always said "from N bytes"
            # even though that is now only true for the fallback rung, and an
            # operator reading it needs to know which estimate they are looking
            # at before trusting the number.
            basis = (
                "exact: turn hit its output-token ceiling"
                if output_tokens_source == "exact_ceiling"
                else "counted from stream text"
                if output_tokens_source == "estimated_text"
                else f"estimated from {stream_state['total_bytes']} raw SSE bytes"
            )
            logger.warning(
                f"[{request_id}] No usage chunk in SSE; output_tokens={output_tokens} ({basis})"
            )

        outcome_tags = dict(tags or {})
        outcome_tags["output_tokens_source"] = output_tokens_source
        # Extra model requests the proxy made inside this turn. Their usage is
        # already summed into the turn's (see _add_round_usage), so a reader
        # that wants one request's size or a call count needs to know.
        if stream_state.get("continuation_rounds"):
            outcome_tags["continuation_rounds"] = stream_state["continuation_rounds"]

        provider_input_tokens = stream_state.get("input_tokens")
        effective_optimized_tokens = optimized_tokens
        effective_original_tokens = original_tokens
        if (
            provider in {"openai", "gemini"}
            and isinstance(provider_input_tokens, int)
            and provider_input_tokens > 0
        ):
            effective_optimized_tokens = provider_input_tokens
            effective_original_tokens = max(original_tokens, provider_input_tokens + tokens_saved)

        cache_read_tokens = stream_state["cache_read_input_tokens"] or 0
        cache_write_tokens = stream_state["cache_creation_input_tokens"] or 0
        cache_write_5m_tokens = stream_state["cache_creation_ephemeral_5m_input_tokens"] or 0
        cache_write_1h_tokens = stream_state["cache_creation_ephemeral_1h_input_tokens"] or 0
        if provider == "anthropic" and isinstance(provider_input_tokens, int):
            # Anthropic's usage.input_tokens already IS the uncached count
            # (tokens after the last cache breakpoint), the field the
            # non-streaming path records. Deriving it from Headroom's own
            # tokenizer count books the estimate's error as uncached input:
            # where the estimate runs over the provider's count (long
            # screenshot-heavy sessions, ~10%) every turn reported tens of
            # thousands of phantom uncached tokens, and where it runs under,
            # real uncached input clamped to 0.
            uncached_input_tokens = max(provider_input_tokens, 0)
        else:
            uncached_input_tokens = max(
                effective_optimized_tokens - cache_read_tokens - cache_write_tokens, 0
            )

        # The provider's own billed input for this turn. Without it the outcome
        # falls back to ``optimized_tokens`` — Headroom's tokenizer estimate of
        # the forwarded messages only (no system prompt, no tool definitions) —
        # and every volume/cost total downstream (dashboard, licence usage
        # report) silently reports the estimate as if it were the bill. Every
        # Claude Code turn is a streamed Anthropic turn, so this was the bulk of
        # Claude traffic.
        billed_provider_input = (
            billed_input_for_provider(
                provider,
                provider_input_tokens,
                cache_read=cache_read_tokens,
                cache_write=cache_write_tokens,
            )
            if isinstance(provider_input_tokens, int)
            else 0
        )

        # Prefix-tracker mutation is provider-specific state that lives
        # outside the metric funnel. Run it before the funnel so the next
        # request inherits correct prefix state regardless of metric path.
        if 200 <= status_code < 300 and prefix_tracker is not None:
            import copy as _copy

            forwarded_messages = body.get("messages", [])
            strip_expansion = getattr(self, "_without_proactive_expansion_messages", None)
            apply_expansion_strip = callable(strip_expansion) and provider == "anthropic"
            if not forwarded_messages and provider == "gemini":
                # Gemini bodies carry contents[] rather than messages[] (Cloud
                # Code Assist nests the payload under body["request"]).
                # Convert with the same helper the Gemini handler used so the
                # tracker walks the same message shape (#3394).
                _gemini_payload = body["request"] if isinstance(body.get("request"), dict) else body
                forwarded_messages, _ = self._gemini_contents_to_messages(
                    _gemini_payload.get("contents", []),
                    _gemini_payload.get("systemInstruction"),
                )
            # Strip memory before removing Anthropic expansion blocks: the
            # verified injection location is against the forwarded messages,
            # and expansion removal can shift indices onto a later client quote.
            forwarded_for_counts = (
                strip_expansion(forwarded_messages) if apply_expansion_strip else forwarded_messages
            )
            stripped_forwarded = strip_injected_memory_for_snapshot(
                forwarded_messages, injected_memory_text
            )
            snapshot_ambiguous = stripped_forwarded is None
            if snapshot_ambiguous:
                forwarded_messages = forwarded_for_counts
            elif apply_expansion_strip:
                forwarded_messages = strip_expansion(stripped_forwarded)
            else:
                forwarded_messages = stripped_forwarded
            next_forwarded = _copy.deepcopy(forwarded_messages)
            next_original = _copy.deepcopy(original_messages or forwarded_messages)
            assistant_messages: list[dict[str, Any]] = []

            if full_sse_data and not full_sse_truncated and provider == "anthropic":
                _parsed = (
                    parsed_response
                    if parsed_response is not None
                    else self._parse_sse_to_response(full_sse_data, provider)
                )
                if _parsed:
                    asst_msg = self._assistant_message_from_response_json(_parsed)
                    if asst_msg is not None:
                        assistant_messages.append(asst_msg)
                        next_forwarded.append(_copy.deepcopy(asst_msg))
                        next_original.append(_copy.deepcopy(asst_msg))

            # Cache-miss attribution (#1313), streaming Anthropic path. Mirror
            # the non-streaming handler: classify BEFORE update_from_response
            # overwrites the last-turn state the classifier reads. Compare the
            # prefix we forwarded this turn (`forwarded_messages`, pre-assistant
            # append) against last turn's.
            # `hasattr` guard: stub trackers in tests may implement only the
            # freeze API, not the full PrefixCacheTracker surface.
            key_fingerprint = None
            if provider == "anthropic" and hasattr(prefix_tracker, "classify_cache_miss"):
                from headroom.cache.miss_forensics import fingerprint_or_none

                key_fingerprint = fingerprint_or_none(
                    body, deferred_tools_keyed=deferred_tools_keyed
                )
                miss = note_cache_attribution(
                    prefix_tracker.classify_cache_miss(
                        cache_read_tokens=cache_read_tokens,
                        current_forwarded_messages=forwarded_messages,
                        key_fingerprint=key_fingerprint,
                        cache_write_tokens=cache_write_tokens,
                        model=model,
                        cache_write_5m_tokens=cache_write_5m_tokens,
                        cache_write_1h_tokens=cache_write_1h_tokens,
                    )
                )
                if miss.is_miss:
                    logger.info(f"[{request_id}] CACHE-MISS-ATTRIBUTION: {miss.describe()}")
                    await self.metrics.record_cache_miss_attribution(
                        provider, miss.reason, miss, model=model
                    )
                if snapshot_ambiguous:
                    prefix_tracker.note_unrecorded_key(key_fingerprint)

            tracker_cache_write = cache_write_tokens
            if provider == "gemini" and tracker_cache_write == 0:
                # Gemini's stream usage reports cache reads only
                # (cachedContentTokenCount); implicit caching has no write
                # counter, so the uncached input portion is the write proxy
                # (same inference as the OpenAI buffered path). Kept as a
                # tracker-local value: Gemini outcomes intentionally report no
                # cache-write concept (#3394).
                tracker_cache_write = max(effective_optimized_tokens - cache_read_tokens, 0)

            if not snapshot_ambiguous:
                message_token_counts = message_token_counts_for_stripped_snapshot(
                    prefix_tracker,
                    forwarded_for_counts,
                    injected_memory_text,
                    extra_messages=tuple(assistant_messages),
                )
                prefix_tracker.update_from_response(
                    cache_read_tokens=cache_read_tokens,
                    cache_write_tokens=tracker_cache_write,
                    messages=next_forwarded,
                    message_token_counts=message_token_counts,
                    original_messages=next_original,
                    key_fingerprint=key_fingerprint,
                    max_frozen_messages=max_frozen_messages_for_injected_memory(
                        injected_memory_text
                    ),
                    cache_usage_reported=bool(stream_state.get("cache_usage_reported")),
                )
        else:
            _note_unreported_cache_use(prefix_tracker, stream_state)

        # Active-compression denominator (``attempted_input_tokens``) is
        # derived inside ``RequestOutcome.from_stream`` as
        # ``optimized_tokens + tokens_saved``. No frozen_message_count
        # propagates to the streaming finalizer yet — per-message
        # live-zone tracking is a follow-up. Without this fallback the
        # dashboard headline collapses to 0% even when compression is
        # happening (issue #455).
        # Thinking split and stop_reason for the streaming path. Streaming is
        # where the agentic traffic is, so without this the split — and the one
        # feedback signal an adaptive ceiling can learn from — would exist only
        # for non-streaming requests, which is close to nowhere in practice.
        #
        # ``parsed_response`` is the reassembled SSE body: it carries the content
        # blocks (thinking among them) and stop_reason, which the raw usage chunk
        # does not. Same helper as the non-streaming path, so a streamed and an
        # unstreamed response of the same shape count the same.
        from headroom.proxy.handlers.anthropic import _thinking_tokens_for

        _stream_thinking = _thinking_tokens_for(parsed_response)
        _stream_stop_reason = (
            parsed_response.get("stop_reason") if isinstance(parsed_response, dict) else None
        )
        if subscription_tracking and provider == "anthropic" and status_code < 400:
            from headroom.proxy.savings_tracker import estimate_request_savings_usd
            from headroom.subscription.tracker import get_subscription_tracker

            sub_tracker = get_subscription_tracker()
            if sub_tracker is not None:
                savings_usd = estimate_request_savings_usd(
                    model,
                    compression_tokens_saved=tokens_saved,
                    cache_read_tokens=cache_read_tokens,
                    cache_write_tokens=cache_write_tokens,
                    cache_write_5m_tokens=cache_write_5m_tokens,
                    cache_write_1h_tokens=cache_write_1h_tokens,
                    uncached_input_tokens=uncached_input_tokens,
                    local_input_tokens=optimized_tokens,
                    provider=outcome_provider,
                )
                sub_tracker.update_contribution(
                    tokens_submitted=optimized_tokens,
                    tokens_saved_compression=tokens_saved,
                    tokens_saved_cache_reads=cache_read_tokens,
                    compression_savings_usd=savings_usd["compression"],
                    cache_savings_usd=savings_usd["provider_cache"],
                )

        outcome = RequestOutcome.from_stream(
            thinking_tokens=_stream_thinking.tokens,
            thinking_inferred=_stream_thinking.inferred,
            stop_reason=_stream_stop_reason,
            body=body,
            provider=outcome_provider,
            model=model,
            request_id=request_id,
            original_tokens=effective_original_tokens,
            optimized_tokens=effective_optimized_tokens,
            provider_input_tokens=billed_provider_input,
            output_tokens=output_tokens,
            tokens_saved=tokens_saved,
            transforms_applied=transforms_applied,
            total_latency_ms=total_latency,
            overhead_ms=optimization_latency,
            tags=outcome_tags,
            client=client,
            status_code=status_code,
            log_full_messages=getattr(self.config, "log_full_messages", False),
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            cache_write_5m_tokens=cache_write_5m_tokens,
            cache_write_1h_tokens=cache_write_1h_tokens,
            uncached_input_tokens=uncached_input_tokens,
            ttfb_ms=stream_state["ttfb_ms"] or total_latency,
            pipeline_timing=pipeline_timing,
            original_messages=original_messages,
            waste_signals=waste_signals,
            conversation_key=conversation_key,
            conversation_tokens_saved=conversation_tokens_saved,
            savings_measure=savings_measure,
        )
        await self._record_request_outcome(outcome)

    async def _stream_response(
        self,
        url: str,
        headers: dict,
        body: dict,
        provider: str,
        model: str,
        request_id: str,
        original_tokens: int,
        optimized_tokens: int,
        tokens_saved: int,
        transforms_applied: list[str],
        tags: dict[str, str],
        optimization_latency: float,
        memory_user_id: str | None = None,
        pipeline_timing: dict[str, float] | None = None,
        prefix_tracker: Any | None = None,
        original_messages: list[dict] | None = None,
        *,
        original_body_bytes: bytes | None = None,
        body_mutated: bool = True,
        mutation_reasons: list[str] | None = None,
        injected_memory_text: InjectedMemory | str | None = None,
        memory_request_ctx: Any | None = None,
        outcome_provider: str | None = None,
        waste_signals: dict[str, int] | None = None,
        session_key: str | None = None,
        conversation_key: str | None = None,
        conversation_tokens_saved: int | None = None,
        subscription_tracking: bool = False,
        savings_measure: ItemMeasure | None = None,
        server_memory_tool_names: frozenset[str] | None = None,
        client_beta: str | None = None,
        serve_ccr_retrieval: bool = False,
        hold_client_calls: bool = True,
        output_arm_key: str | None = None,
        declared_context_limit: int | None = None,
        deferred_tools_keyed: bool = False,
    ) -> Response | StreamingResponse:
        """Stream response with metrics tracking and memory tool handling.

        Parses SSE events to extract actual usage information from the API response
        for accurate token counting and cost calculation.

        When the proxy injected memory tools (``server_memory_tool_names``),
        this method streams live but withholds those tool calls from the
        client, executes them, and streams server-side continuation rounds
        into the same client message until no memory tool call remains.
        """
        session_key = session_key or self._get_session_key(body)

        # Guard everything up to the generator's own try/finally (which owns
        # cleanup once streaming starts): any exception here — including
        # asyncio.CancelledError from a client disconnect mid-setup — must
        # still release session_key, or it wedges in _active_streams forever
        # and every later request on this session gets stuck 202-queued.
        try:
            return await self._stream_response_inner(
                url=url,
                headers=headers,
                body=body,
                provider=provider,
                model=model,
                request_id=request_id,
                original_tokens=original_tokens,
                optimized_tokens=optimized_tokens,
                tokens_saved=tokens_saved,
                transforms_applied=transforms_applied,
                tags=tags,
                optimization_latency=optimization_latency,
                memory_user_id=memory_user_id,
                pipeline_timing=pipeline_timing,
                prefix_tracker=prefix_tracker,
                original_messages=original_messages,
                original_body_bytes=original_body_bytes,
                body_mutated=body_mutated,
                mutation_reasons=mutation_reasons,
                injected_memory_text=injected_memory_text,
                memory_request_ctx=memory_request_ctx,
                outcome_provider=outcome_provider,
                waste_signals=waste_signals,
                session_key=session_key,
                conversation_key=conversation_key,
                conversation_tokens_saved=conversation_tokens_saved,
                subscription_tracking=subscription_tracking,
                savings_measure=savings_measure,
                server_memory_tool_names=server_memory_tool_names,
                client_beta=client_beta,
                serve_ccr_retrieval=serve_ccr_retrieval,
                hold_client_calls=hold_client_calls,
                output_arm_key=output_arm_key,
                declared_context_limit=declared_context_limit,
                deferred_tools_keyed=deferred_tools_keyed,
            )
        except (Exception, asyncio.CancelledError):
            self._cleanup_mid_turn_stream(session_key)
            raise

    async def _stream_response_inner(
        self,
        url: str,
        headers: dict,
        body: dict,
        provider: str,
        model: str,
        request_id: str,
        original_tokens: int,
        optimized_tokens: int,
        tokens_saved: int,
        transforms_applied: list[str],
        tags: dict[str, str],
        optimization_latency: float,
        memory_user_id: str | None,
        pipeline_timing: dict[str, float] | None,
        prefix_tracker: Any | None,
        original_messages: list[dict] | None,
        original_body_bytes: bytes | None,
        body_mutated: bool,
        mutation_reasons: list[str] | None,
        injected_memory_text: InjectedMemory | str | None,
        memory_request_ctx: Any | None,
        outcome_provider: str | None,
        waste_signals: dict[str, int] | None,
        session_key: str,
        conversation_key: str | None = None,
        conversation_tokens_saved: int | None = None,
        subscription_tracking: bool = False,
        savings_measure: ItemMeasure | None = None,
        server_memory_tool_names: frozenset[str] | None = None,
        client_beta: str | None = None,
        serve_ccr_retrieval: bool = False,
        hold_client_calls: bool = True,
        output_arm_key: str | None = None,
        declared_context_limit: int | None = None,
        deferred_tools_keyed: bool = False,
    ) -> Response | StreamingResponse:
        """Actual streaming implementation, guarded by _stream_response's cleanup wrapper."""
        from fastapi.responses import Response, StreamingResponse
        from starlette.background import BackgroundTask

        from headroom.proxy.helpers import MAX_SSE_BUFFER_SIZE

        # Identify the harness (codex / claude-code / aider / cursor /
        # ...) from the *client's* User-Agent before copilot-auth
        # potentially rewrites headers for upstream.
        client = classify_client(headers)
        # Mid-turn message coalescing (queueing a concurrent same-session
        # request and later replaying it via a `headroom_pending_messages`
        # SSE event) is a Claude Code-only protocol. Only register the stream
        # as active for coalescing when the client can consume that protocol,
        # so concurrent requests from other harnesses (e.g. OpenCode subagents
        # that share a body-derived session key) are streamed normally instead
        # of being swallowed. (#1608)
        if supports_mid_turn_coalescing(client):
            self._active_streams.add(session_key)

        # Before the guard: its learned-limit lookup is keyed on the credential
        # actually sent, the same one the 400 learning below keys on.
        headers = await apply_copilot_api_auth(headers, url=url)
        if provider == "openai":
            headers = apply_openai_api_key_fallback(
                headers,
                upstream_url=url,
                config=self.config,
                request_id=request_id,
            )

        # Context-limit guard (see headroom/proxy/context_guard.py): rewrites
        # only the client-bound message_start bytes when the forwarded request
        # is near the model's real window, so clients whose auto-compaction
        # keys off reported usage compact gracefully instead of looping on
        # prompt-too-long 400s. Metrics below parse the original upstream
        # bytes and are unaffected.
        context_guard = None
        if provider == "anthropic":
            from headroom.proxy.context_guard import (
                StreamUsageGuard,
                believed_context_limit,
                context_guard_enabled,
                credential_scope_from_headers,
                effective_context_limit,
            )

            try:
                if context_guard_enabled():
                    # The window the client declared for this model
                    # (x-headroom-model-context) is the one compression used,
                    # so the gauge must follow it too, not the registry's.
                    _guard_model_limit = (
                        declared_context_limit
                        if declared_context_limit is not None
                        else self.anthropic_provider.get_context_limit(model)
                    )
                    _guard_beta = headers.get("anthropic-beta")
                    _guard_scope = credential_scope_from_headers(headers)
                    context_guard = StreamUsageGuard(
                        # The client's gauge follows the beta the client
                        # sent; session-sticky merging can add context-1m to
                        # the outbound header after the client dropped it.
                        # None: the caller did not say, use the outbound one.
                        believed_limit=believed_context_limit(
                            _guard_model_limit,
                            _guard_beta if client_beta is None else client_beta,
                        ),
                        effective_limit=effective_context_limit(
                            model, _guard_model_limit, _guard_beta, scope=_guard_scope
                        ),
                        request_id=request_id,
                    )
            except Exception:
                logger.debug("context_guard setup skipped", exc_info=True)

        def _guard_client_bytes(data: bytes) -> bytes:
            """Client-bound bytes through the context guard, when there is one."""
            return context_guard.feed(data) if context_guard is not None else data

        def _drain_context_guard() -> bytes:
            """Held-back guard bytes, once. Safe to call on any exit path."""
            if context_guard is None:
                return b""
            try:
                return context_guard.flush()
            except Exception:
                logger.debug("context_guard flush skipped", exc_info=True)
                return b""

        start_time = time.time()

        # Byte-faithful forwarding (PR-A3, fixes P0-2). Resolve outbound
        # bytes once before entering the connection-retry loop. When a
        # transform mutated the body we re-serialize canonically; otherwise
        # we forward the original client bytes verbatim.
        from headroom.proxy.anthropic_wire import is_safeguard_capable_request
        from headroom.proxy.body_forwarding import select_outbound_body
        from headroom.proxy.helpers import (
            capture_codex_wire_debug,
            codex_wire_debug_enabled,
            log_outbound_request,
        )
        from headroom.proxy.turn_telemetry import note_forwarded_body

        outbound = select_outbound_body(
            body=body,
            original_body_bytes=original_body_bytes,
            body_mutated=body_mutated,
            mutation_reasons=list(mutation_reasons or []),
        )
        outbound_bytes, outbound_source = outbound.content, outbound.source
        note_forwarded_body(outbound_bytes, url)
        outbound_headers = {**headers, "content-type": "application/json"}
        log_outbound_request(
            forwarder="streaming",
            method="POST",
            path=url,
            body_bytes_count=len(outbound_bytes),
            body_mutated=body_mutated,
            mutation_reasons=list(mutation_reasons or []),
            request_id=request_id,
            source=outbound_source,
            dropped_mutation_reasons=outbound.dropped_mutation_reasons,
        )
        safeguard_capable = provider == "anthropic" and is_safeguard_capable_request(
            body, headers.get("anthropic-beta")
        )
        _codex_wire_debug = (
            codex_wire_debug_enabled()
            and not safeguard_capable
            and provider == "openai"
            and "/responses" in url
        )
        if _codex_wire_debug:
            capture_codex_wire_debug(
                "http_stream_upstream_request",
                request_id=request_id,
                transport="http_sse",
                direction="headroom_to_upstream",
                method="POST",
                url=url,
                headers=outbound_headers,
                body=body,
                metadata={
                    "body_bytes": len(outbound_bytes),
                    "body_mutated": body_mutated,
                    "mutation_reasons": list(mutation_reasons or []),
                    "tokens_saved": tokens_saved,
                    "transforms_applied": transforms_applied,
                },
            )

        # Mutable state for the generator to update
        stream_state: dict[str, Any] = {
            "input_tokens": None,
            "output_tokens": None,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_creation_ephemeral_5m_input_tokens": 0,
            "cache_creation_ephemeral_1h_input_tokens": 0,
            "total_bytes": 0,
            # Buffer for incomplete SSE events (bytes, per PR-A8 / P1-8).
            # We split events on the ``\n\n`` byte sequence and decode
            # each complete event as UTF-8 only after the boundary is
            # found, so multi-byte characters split across TCP reads do
            # not corrupt downstream parsing.
            "sse_buffer": bytearray(),
            "output_counter": StreamOutputCounter(),
            "ttfb_ms": None,  # Time to first byte from upstream
            "stream_failed": False,
            "stream_terminal": False,
            "gemini_candidate_count": _gemini_requested_candidates(body),
            "sse_dialect": (
                "anthropic"
                if provider == "anthropic"
                else "gemini"
                if provider == "gemini"
                else "responses"
                if urlsplit(url).path.rstrip("/").endswith("/responses")
                else "chat"
            ),
        }

        # Track if we need to handle memory tools: only those the proxy injected.
        memory_enabled = (
            memory_user_id is not None
            and self.memory_handler is not None
            and provider == "anthropic"
            and bool(server_memory_tool_names)
        )
        # Anthropic withholds headroom_retrieve through the memory filter;
        # chat, Responses and Gemini streams through a RetrievalStreamFilter.
        serve_retrieval_other_dialect = serve_ccr_retrieval and provider in ("openai", "gemini")
        serve_ccr_retrieval = serve_ccr_retrieval and provider == "anthropic"

        # Open connection before generator to capture upstream response headers
        # (needed to forward ratelimit headers to the client via StreamingResponse)
        assert self.http_client is not None, "http_client must be initialized before streaming"
        try:
            retry_attempts = max(1, getattr(self.config, "retry_max_attempts", 3))
            upstream_response = None
            last_connect_error = None

            for attempt in range(retry_attempts):
                # Resolved per attempt: a watchdog expiry may have swapped the
                # clients, and the retry belongs on the fresh one.
                streaming_client = self._select_streaming_client(url)
                request_trace = RequestWriteTrace()
                try:
                    _upstream_req = streaming_client.build_request(
                        "POST", url, content=outbound_bytes, headers=outbound_headers
                    )
                    _upstream_req.extensions["trace"] = request_trace
                    upstream_response = await streaming_client.send(_upstream_req, stream=True)
                    if _codex_wire_debug:
                        capture_codex_wire_debug(
                            "http_stream_upstream_response_headers",
                            request_id=request_id,
                            transport="http_sse",
                            direction="upstream_to_headroom",
                            method="POST",
                            url=url,
                            headers=dict(upstream_response.headers),
                            status_code=upstream_response.status_code,
                        )
                    # Retry transient overloads (429 rate-limit, 529 overloaded)
                    # honoring Retry-After — the streaming sibling of the
                    # _retry_request path (#1221); on exhaustion, fall through to
                    # forward the status to the client.
                    if (
                        upstream_response.status_code in RETRYABLE_OVERLOAD_STATUSES
                        and self.config.retry_enabled
                        and attempt < retry_attempts - 1
                        and not overload_retry_is_futile(
                            upstream_response,
                            self.config.retry_max_delay_ms,
                            retries_left=retry_attempts - attempt - 1,
                        )
                    ):
                        delay_with_jitter = retry_after_ms(
                            upstream_response, self.config.retry_max_delay_ms
                        ) or jitter_delay_ms(
                            self.config.retry_base_delay_ms,
                            self.config.retry_max_delay_ms,
                            attempt,
                        )
                        await upstream_response.aclose()
                        logger.warning(
                            f"[{request_id}] Upstream {upstream_response.status_code} "
                            f"(attempt {attempt + 1}/{retry_attempts}), "
                            f"retrying in {delay_with_jitter:.0f}ms"
                        )
                        await asyncio.sleep(delay_with_jitter / 1000)
                        continue
                    break
                # Retry any transport-level failure while opening the upstream
                # stream — including HTTP/2 protocol errors (Local/RemoteProtocol
                # `StreamReset`) from a poisoned shared h2 connection. This runs
                # before any body byte is forwarded to the client, so re-sending
                # on a fresh connection is safe and avoids a 502. (#1639)
                # A raw ssl.SSLError escapes httpx's TransportError mapping; it is
                # retried only if the request write failed (RequestWriteTrace).
                except (httpx.TransportError, ssl.SSLError) as e:
                    last_connect_error = e
                    if attempt >= retry_attempts - 1 or request_trace.forbids_retry(e):
                        raise

                    delay_with_jitter = jitter_delay_ms(
                        self.config.retry_base_delay_ms,
                        self.config.retry_max_delay_ms,
                        attempt,
                    )
                    logger.warning(
                        f"[{request_id}] Connection error to upstream API "
                        f"(attempt {attempt + 1}/{retry_attempts}): {e!r}; "
                        f"retrying in {delay_with_jitter:.0f}ms"
                    )
                    await asyncio.sleep(delay_with_jitter / 1000)

            if upstream_response is None:
                raise last_connect_error or RuntimeError("upstream connection did not start")
        # Retries exhausted (or a transport failure escaped the loop): emit a
        # clean SSE error instead of letting an h2 StreamReset bubble up as an
        # unhandled 502. Covers ConnectError/timeouts and Local/RemoteProtocol-
        # Error. (#1639)
        #
        # The status MUST stay non-2xx. No body byte has been forwarded yet, so
        # the status line is still ours to set, and a 200 here is
        # indistinguishable — to every Anthropic/OpenAI SDK — from a successful
        # stream that produced no events: the client reports "empty or malformed
        # response (HTTP 200)" and cannot retry, because 200 is not retryable.
        # 502 keeps the structured SSE body for clients that read it while
        # letting SDK retry logic treat a transient upstream transport failure
        # as what it is.
        except (httpx.TransportError, ssl.SSLError) as e:
            error_msg = str(e) or repr(e)
            logger.error(f"[{request_id}] Connection error to upstream API: {error_msg}")
            self.metrics.record_upstream_connection_error(provider)
            # A corporate TLS-inspection root the proxy does not trust shows up
            # here as CERTIFICATE_VERIFY_FAILED. Name the issuer and the fix so
            # the agent's error line is actionable instead of a bare 502.
            from headroom.proxy.tls_diagnostics import describe_upstream_failure_async

            tls_hint = await describe_upstream_failure_async(e, url)
            # The exception text itself stays in the log above: it names the
            # resolved upstream host and address (public_errors module doc).
            error_body = public_errors.anthropic_error_body(
                public_errors.classify_or_internal(e),
                request_id=request_id,
                error_type="connection_error",
                hint=tls_hint,
            )

            async def _error_gen():
                yield f"event: error\ndata: {json.dumps(error_body)}\n\n".encode()

            self._cleanup_mid_turn_stream(session_key)
            return StreamingResponse(
                _error_gen(),
                status_code=gateway_timeout_status(e, 502),
                media_type="text/event-stream",
            )

        # Capture Codex rate-limit window data from the upstream response
        # headers, for *every* status. Codex (gpt-5.x) almost always streams, so
        # without this the session/weekly windows surfaced in ``/stats`` and the
        # dashboard would only refresh on the rare non-streaming reply. We do this
        # *before* the error early-return below so a streaming 429/5xx — the moment
        # usage is most relevant — still refreshes the windows, matching the
        # non-streaming HTTP handlers which capture on all statuses.
        # ``update_from_headers`` is a no-op when the response carries no
        # ``x-codex-*`` headers (e.g. the Anthropic streaming path), so this is
        # safe to call unconditionally.
        from headroom.subscription.codex_rate_limits import (
            get_codex_rate_limit_state,
        )

        get_codex_rate_limit_state().update_from_headers(dict(upstream_response.headers))

        if upstream_response.status_code >= 400:
            logger.warning(
                "[%s] Upstream provider returned an error; forwarding it to the client status=%s url=%s",
                request_id,
                upstream_response.status_code,
                _path_for_log(url),
            )
            # Diagnostic dump of the erroring request — parity with the
            # non-streaming handlers, which dump on >=400 but never fire for a
            # streaming turn (Claude Code streams every request, so the most
            # common 400s were invisible). Same gating: OFF by default, never
            # in stateless mode, content redacted unless HEADROOM_DEBUG_DUMP=full.
            # Dump the bytes that went on the wire, not ``body``: when the edits
            # are dropped (source="passthrough") ``body`` shows a request that
            # never left the proxy.
            write_upstream_error_dump(
                getattr(self, "config", None),
                request_id=request_id,
                url=url,
                status=upstream_response.status_code,
                provider=provider,
                model=model,
                body=outbound_bytes,
                body_source=outbound_source,
                transforms=transforms_applied,
                stream=True,
            )

            response_headers = dict(upstream_response.headers)
            response_headers.pop("content-length", None)
            response_headers.pop("transfer-encoding", None)
            response_headers.pop("connection", None)
            response_headers.pop("content-encoding", None)

            try:
                error_content = await upstream_response.aread()
            except Exception as read_error:
                logger.warning(
                    "[%s] Failed reading upstream error body status=%s url=%s error=%s",
                    request_id,
                    upstream_response.status_code,
                    _path_for_log(url),
                    read_error,
                )
                error_content = json.dumps(
                    {
                        "error": {
                            "message": "Failed to read upstream error response body",
                            "details": str(read_error),
                        }
                    }
                ).encode("utf-8")
                response_headers["content-type"] = "application/json"
            finally:
                await upstream_response.aclose()

            if provider == "anthropic" and upstream_response.status_code == 400:
                # Diagnostic only: whatever it makes of the body, the client
                # still gets the upstream error below.
                try:
                    from headroom.proxy.context_guard import (
                        credential_scope_from_headers,
                        note_prompt_too_long,
                    )

                    note_prompt_too_long(
                        model,
                        headers.get("anthropic-beta"),
                        error_content,
                        scope=credential_scope_from_headers(headers),
                    )
                except Exception:
                    logger.debug("context_guard: limit learning skipped", exc_info=True)

            if _codex_wire_debug:
                _error_text: str | None = None
                _error_body: Any = None
                try:
                    _error_text = error_content.decode("utf-8")
                    _error_body = json.loads(_error_text)
                    _error_text = None
                except Exception:
                    with contextlib.suppress(Exception):
                        _error_text = error_content.decode("utf-8", errors="replace")
                capture_codex_wire_debug(
                    "http_stream_upstream_error_response",
                    request_id=request_id,
                    transport="http_sse",
                    direction="upstream_to_headroom",
                    method="POST",
                    url=url,
                    headers=response_headers,
                    body=_error_body,
                    raw_text=_error_text,
                    status_code=upstream_response.status_code,
                )

            stream_state["total_bytes"] = len(error_content)
            await self._finalize_stream_response(
                body=body,
                provider=provider,
                outcome_provider=outcome_provider,
                model=model,
                request_id=request_id,
                original_tokens=original_tokens,
                optimized_tokens=optimized_tokens,
                tokens_saved=tokens_saved,
                transforms_applied=transforms_applied,
                optimization_latency=optimization_latency,
                stream_state=stream_state,
                start_time=start_time,
                tags=tags,
                pipeline_timing=pipeline_timing,
                prefix_tracker=prefix_tracker,
                original_messages=original_messages,
                injected_memory_text=injected_memory_text,
                client=client,
                waste_signals=waste_signals,
                status_code=upstream_response.status_code,
                conversation_key=conversation_key,
                conversation_tokens_saved=conversation_tokens_saved,
                subscription_tracking=subscription_tracking,
                savings_measure=savings_measure,
                deferred_tools_keyed=deferred_tools_keyed,
            )
            self._cleanup_mid_turn_stream(session_key)
            return Response(
                content=error_content,
                status_code=upstream_response.status_code,
                headers=response_headers,
            )

        # Forward upstream rate-limit headers to the client. We pass both the
        # generic ``*ratelimit*`` headers (Anthropic) and Codex's ``x-codex-*``
        # window/credit headers — the latter do not contain the ``ratelimit``
        # substring, so without the second clause the Codex CLI's own
        # session/weekly display would stop updating on the streaming path.
        # We also forward the ``request-id`` family: clients such as Claude Code
        # record it per transcript turn, and downstream usage/cost tools dedup by
        # message id + request id. ``x-litellm-key-*`` carries the per-key
        # spend/budget envelope a LiteLLM virtual key reports per request;
        # downstream status widgets read it from the streaming response the
        # same way they already do from the buffered path. GitHub Copilot keys
        # its AI-credit accounting off ``x-github-*`` / ``*copilot*`` headers;
        # without them the Copilot CLI marks streamed usage records
        # ``aiCreditsStatus: unavailable`` and silently under-reports credits.
        # The buffered
        # (non-streaming) path already forwards every upstream header, so
        # this keeps the two paths symmetric.
        forwarded_headers = {
            k: v
            for k, v in upstream_response.headers.items()
            if "ratelimit" in k.lower()
            or k.lower().startswith("x-codex")
            or k.lower().startswith("x-litellm-key-")
            or k.lower().startswith("x-github")
            or "copilot" in k.lower()
            or k.lower() in ("request-id", "anthropic-request-id", "x-request-id")
        }
        # Headroom's own compression metrics, as the buffered path stamps them.
        # Every counted value is known before the first byte, and streaming is
        # how real coding agents talk to the proxy, so without these a client
        # (or a metering layer in front of it) never learns what its request
        # saved.
        forwarded_headers["x-headroom-tokens-before"] = str(original_tokens)
        forwarded_headers["x-headroom-tokens-after"] = str(optimized_tokens)
        forwarded_headers["x-headroom-tokens-saved"] = str(tokens_saved)
        forwarded_headers["x-headroom-model"] = model
        if transforms_applied:
            from headroom.proxy.cost import header_safe_transforms

            forwarded_headers["x-headroom-transforms"] = ",".join(
                header_safe_transforms(transforms_applied)
            )

        async def generate():
            nonlocal body, memory_enabled  # May need to modify for continuation requests

            # Bytes-level mirror of the SSE stream for memory/prefix
            # tracking. PR-A8 / P1-8: keep this as bytes too — we
            # decode only after a complete `\n\n`-terminated event has
            # been collected, so split UTF-8 bytes never produce
            # corrupted strings. Bounded by MAX_SSE_BUFFER_SIZE; once it
            # overflows it keeps only a prefix/suffix and full-stream
            # consumers are disabled.
            full_sse_bytes = bytearray()
            full_sse_truncated = False
            parsed_response = None  # Set by memory block; used by CCR + prefix tracker
            completed_normally = False
            # Set when the client hangs up after the terminal event; it marks
            # the outcome only, so pending messages are not drained into a
            # stream nobody reads.
            client_left_after_terminal = False
            # A terminal event the client was handed, not just one parsed from
            # upstream: the memory filter holds message_stop until the end.
            client_got_terminal = False
            pending_messages: list[dict] = []
            # Anthropic reports cache use before anything else, so its silence
            # means none; others may report it last.
            if 200 <= upstream_response.status_code < 300 and (
                provider != "anthropic" or url_host(url) != "api.anthropic.com"
            ):
                stream_state["answer_started_at"] = time.time()
            # Proxy-injected memory tools are invisible to the client, so their
            # tool_use blocks must never reach it (GH #2195).
            from headroom.ccr.tool_injection import CCR_TOOL_NAME

            # Memory tools are withheld only when this request can run them;
            # the continuation must classify calls exactly as the filter did.
            filter_memory_tool_names = (
                server_memory_tool_names or frozenset() if memory_enabled else frozenset()
            )
            proxy_tool_names = filter_memory_tool_names | (
                frozenset({CCR_TOOL_NAME}) if serve_ccr_retrieval else frozenset()
            )
            memory_filter = (
                MemoryToolStreamFilter(
                    proxy_tool_names, hold_tool_use=serve_ccr_retrieval and hold_client_calls
                )
                if proxy_tool_names
                else None
            )
            # A withheld retrieval needs the round rebuilt for its continuation.
            retrieval_tracking = serve_ccr_retrieval
            retrieval_filter: RetrievalStreamFilter | None = (
                retrieval_filter_for(stream_state["sse_dialect"], model)
                if serve_retrieval_other_dialect
                else None
            )

            def _client_frame(frame: bytes) -> bytes:
                """``_guard_client_bytes``, noting when the terminal event goes out."""
                nonlocal client_got_terminal
                guarded = _guard_client_bytes(frame)
                if guarded and not client_got_terminal:
                    if memory_filter is None and retrieval_filter is None:
                        # Unfiltered, the client gets each whole chunk once it
                        # is parsed, so every event the parser has seen.
                        client_got_terminal = stream_state["stream_terminal"]
                    else:
                        # Filtered frames are complete events the filter decoded.
                        client_got_terminal = any(
                            _sse_event_outcome(name, data, stream_state["sse_dialect"])[1]
                            for name, data in parse_sse_events_from_byte_buffer(bytearray(frame))
                        )
                return guarded

            try:
                async with contextlib.aclosing(upstream_response) as response:
                    sse_chunk_index = 0
                    async for chunk in response.aiter_bytes():
                        sse_chunk_index += 1
                        # Record TTFB on first chunk
                        if stream_state["ttfb_ms"] is None:
                            stream_state["ttfb_ms"] = (time.time() - start_time) * 1000

                        stream_state["total_bytes"] += len(chunk)

                        # PR-A8 / P1-8: append bytes verbatim. The
                        # buffer is a ``bytearray`` and event boundaries
                        # are located in bytes; decoding happens per
                        # complete event in the SSE splitter helper. The
                        # shared parser drops oversized unterminated events.
                        stream_state["sse_buffer"].extend(chunk)

                        if _codex_wire_debug:
                            capture_codex_wire_debug(
                                "http_stream_upstream_chunk",
                                request_id=request_id,
                                transport="http_sse",
                                direction="upstream_to_headroom",
                                method="POST",
                                url=url,
                                raw_text=chunk.decode("utf-8", errors="replace"),
                                metadata={
                                    "chunk": sse_chunk_index,
                                    "byte_count": len(chunk),
                                },
                            )

                        # Buffer SSE data for memory processing and/or prefix tracker
                        _track_sse = (
                            _codex_wire_debug
                            or memory_enabled
                            or retrieval_tracking
                            or (prefix_tracker is not None and provider == "anthropic")
                        )
                        if _track_sse and not full_sse_truncated:
                            if append_bounded_sse_bytes(full_sse_bytes, chunk, MAX_SSE_BUFFER_SIZE):
                                logger.warning(
                                    "[%s] Full-stream SSE buffer exceeded maximum size "
                                    "(%d bytes), disabling full-stream consumers",
                                    request_id,
                                    MAX_SSE_BUFFER_SIZE,
                                )
                                memory_enabled = False
                                retrieval_tracking = False
                                full_sse_truncated = True

                        # Parse complete SSE events from buffer. A failure (e.g.
                        # invalid UTF-8) is raised once the chunk is forwarded:
                        # malformed upstream content still reaches the client.
                        parse_error: Exception | None = None
                        try:
                            usage = self._parse_sse_usage_from_buffer(stream_state, provider)
                        except Exception as e:
                            usage, parse_error = None, e
                        if usage:
                            if "input_tokens" in usage:
                                stream_state["input_tokens"] = usage["input_tokens"]
                            if "output_tokens" in usage:
                                stream_state["output_tokens"] = usage["output_tokens"]
                            if "cache_read_input_tokens" in usage:
                                stream_state["cache_read_input_tokens"] = usage[
                                    "cache_read_input_tokens"
                                ]
                            if "cache_creation_input_tokens" in usage:
                                stream_state["cache_creation_input_tokens"] = usage[
                                    "cache_creation_input_tokens"
                                ]
                            if usage.get("cache_usage_reported"):
                                stream_state["cache_usage_reported"] = True
                            _note_cache_use(prefix_tracker, stream_state)
                            if "cache_creation_ephemeral_5m_input_tokens" in usage:
                                stream_state["cache_creation_ephemeral_5m_input_tokens"] = usage[
                                    "cache_creation_ephemeral_5m_input_tokens"
                                ]
                            if "cache_creation_ephemeral_1h_input_tokens" in usage:
                                stream_state["cache_creation_ephemeral_1h_input_tokens"] = usage[
                                    "cache_creation_ephemeral_1h_input_tokens"
                                ]

                        # Always stream immediately — buffering breaks
                        # real-time clients (LangGraph, LangChain, etc.)
                        # The context guard runs last, on exactly what the
                        # client receives (after the memory filter), and may
                        # hold back bytes only until the first complete event.
                        # Yielded only after the chunk is parsed: a client may
                        # hang up on the terminal event (Codex does), closing
                        # this generator at the yield.
                        if memory_filter is not None:
                            client_frames = memory_filter.feed(chunk)
                        elif retrieval_filter is not None:
                            client_frames = retrieval_filter.feed(chunk)
                        else:
                            client_frames = [chunk]
                        for frame in client_frames:
                            guarded_frame = _client_frame(frame)
                            if guarded_frame:
                                yield guarded_frame
                        if parse_error is not None:
                            raise parse_error

                # Memory tool handling after stream completes
                # Chunks were already yielded in real-time above, so we only
                # do silent background processing here — no yielding.
                #
                # PR-A8 / P1-8: full_sse_bytes accumulated as bytes; we
                # decode here in one shot now that the stream is
                # complete (the entire payload is a closed sequence of
                # complete events). Invalid UTF-8 at this point would
                # be an upstream protocol violation — surface loudly,
                # except for a truncated bounded prefix/suffix splice.
                if full_sse_bytes and full_sse_truncated:
                    full_sse_data = full_sse_bytes.decode("utf-8", errors="replace")
                else:
                    full_sse_data = full_sse_bytes.decode("utf-8") if full_sse_bytes else ""

                if (memory_enabled or retrieval_tracking) and full_sse_data:
                    # Check for Claude Code credential error
                    if "only authorized for use with Claude Code" in full_sse_data:
                        logger.warning(
                            f"[{request_id}] Memory: Claude Code subscription credentials "
                            "do not support custom tool injection. Set ANTHROPIC_API_KEY "
                            "environment variable or use --no-memory-tools flag."
                        )
                        if memory_filter is not None:
                            for frame in memory_filter.closing_frames():
                                guarded_frame = _client_frame(frame)
                                if guarded_frame:
                                    yield guarded_frame
                        guarded_tail = _drain_context_guard()
                        if guarded_tail:
                            yield guarded_tail
                        return

                    # Parse SSE to get response JSON
                    parsed_response = self._parse_sse_to_response(full_sse_data, provider)

                    if memory_filter is not None:
                        async for frame in self._continue_memory_tool_stream(
                            memory_filter,
                            parsed_response,
                            url=url,
                            outbound_headers=outbound_headers,
                            outbound_bytes=outbound_bytes,
                            memory_user_id=memory_user_id,
                            memory_request_ctx=memory_request_ctx,
                            server_memory_tool_names=filter_memory_tool_names,
                            stream_state=stream_state,
                            request_id=request_id,
                            serve_retrieval=serve_ccr_retrieval,
                            hold_client_calls=hold_client_calls,
                            history=original_messages,
                            prefix_tracker=prefix_tracker,
                        ):
                            guarded_frame = _client_frame(frame)
                            if guarded_frame:
                                yield guarded_frame
                        memory_filter = None
                        parsed_response = (
                            stream_state.pop("memory_client_message", None) or parsed_response
                        )

                if memory_filter is not None:
                    # Memory detection was skipped (empty stream or buffer cap):
                    # still run the withheld calls, then end the message.
                    async for frame in self._continue_memory_tool_stream(
                        memory_filter,
                        None,
                        url=url,
                        outbound_headers=outbound_headers,
                        outbound_bytes=outbound_bytes,
                        memory_user_id=memory_user_id,
                        memory_request_ctx=memory_request_ctx,
                        server_memory_tool_names=filter_memory_tool_names,
                        stream_state=stream_state,
                        request_id=request_id,
                        serve_retrieval=serve_ccr_retrieval,
                        hold_client_calls=hold_client_calls,
                        history=original_messages,
                    ):
                        guarded_frame = _client_frame(frame)
                        if guarded_frame:
                            yield guarded_frame

                if retrieval_filter is not None:
                    async for frame in self._continue_retrieval_stream(
                        retrieval_filter,
                        url=url,
                        outbound_headers=outbound_headers,
                        outbound_bytes=outbound_bytes,
                        provider=provider,
                        stream_state=stream_state,
                        request_id=request_id,
                        history=(
                            original_messages
                            if original_messages is not None
                            else original_body_bytes
                        ),
                        prefix_tracker=prefix_tracker,
                    ):
                        guarded_frame = _client_frame(frame)
                        if guarded_frame:
                            yield guarded_frame
                    retrieval_filter = None

                # A stream that ended before its first complete event may
                # leave held-back bytes in the context guard; release them,
                # after the memory filter's held tail so the final
                # message_delta is still nudged. Every exit does this,
                # including the error paths below: bytes the guard is holding
                # are bytes the upstream already sent, and dropping them
                # silently truncates the client's stream.
                guarded_tail = _drain_context_guard()
                if guarded_tail:
                    yield guarded_tail

                # CCR Feedback: Record headroom_retrieve tool calls for TOIN learning.
                # In streaming mode, the client handles actual retrieval, but we
                # still need to record the event so TOIN learns which fields matter.
                if self.config.ccr_inject_tool and full_sse_data and not full_sse_truncated:
                    ccr_parsed = (
                        parsed_response
                        if parsed_response
                        else self._parse_sse_to_response(full_sse_data, provider)
                    )
                    if ccr_parsed:
                        self._record_ccr_feedback_from_response(ccr_parsed, provider, request_id)
                if _codex_wire_debug:
                    _debug_parsed_response = (
                        parsed_response
                        if parsed_response
                        else self._parse_sse_to_response(full_sse_data, provider)
                        if full_sse_data and not full_sse_truncated
                        else None
                    )
                    capture_codex_wire_debug(
                        "http_stream_upstream_complete",
                        request_id=request_id,
                        transport="http_sse",
                        direction="upstream_to_headroom",
                        method="POST",
                        url=url,
                        headers=dict(upstream_response.headers),
                        body=_debug_parsed_response,
                        raw_text=full_sse_data,
                        status_code=upstream_response.status_code,
                        metadata={
                            "total_bytes": stream_state["total_bytes"],
                            "raw_text_truncated": full_sse_truncated,
                        },
                    )
                completed_normally = (
                    stream_state["stream_terminal"] and not stream_state["stream_failed"]
                )

            except (GeneratorExit, asyncio.CancelledError):
                # Codex closes the connection as soon as it reads
                # response.completed, before the upstream EOF ends the loop.
                client_left_after_terminal = (
                    client_got_terminal and not stream_state["stream_failed"]
                )
                raise
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as e:
                logger.error(f"[{request_id}] Connection error to upstream API: {e!r}")
                guarded_tail = _drain_context_guard()
                if guarded_tail:
                    yield guarded_tail
                error_event = public_errors.anthropic_error_body(
                    public_errors.classify_or_internal(e),
                    request_id=request_id,
                    error_type="connection_error",
                )
                yield f"event: error\ndata: {json.dumps(error_event)}\n\n".encode()
            except httpx.HTTPStatusError as e:
                logger.error(f"[{request_id}] HTTP error from upstream API: {e}")
                guarded_tail = _drain_context_guard()
                if guarded_tail:
                    yield guarded_tail
                # Forward the upstream error response
                yield e.response.content
            except MemoryToolStreamOverflowError as e:
                # The filter dropped what it withheld; end the stream rather
                # than forward it.
                if retrieval_filter is not None:
                    logger.error(f"[{request_id}] CCR: {e}; ending the stream")
                    yield retrieval_filter.error_frame("Internal error")
                    return
                logger.error(f"[{request_id}] Memory: {e}; ending the stream")
                error_event = public_errors.anthropic_error_body(
                    public_errors.INTERNAL_ERROR, request_id=request_id
                )
                yield f"event: error\ndata: {json.dumps(error_event)}\n\n".encode()
            except Exception as e:
                # Name the type and where it was raised: httpx transport errors
                # raised mid-stream often have an empty str(), which logged as a
                # bare "error:" line. Messages and the full traceback can quote
                # request or response content, so describe_exception includes
                # them only with HEADROOM_DEBUG_DUMP=full.
                logger.error(
                    "[%s] Unexpected streaming error: %s", request_id, describe_exception(e)
                )
                guarded_tail = _drain_context_guard()
                if guarded_tail:
                    yield guarded_tail
                error_event = public_errors.anthropic_error_body(
                    public_errors.classify_or_internal(e),
                    request_id=request_id,
                    error_type="api_error",
                )
                yield f"event: error\ndata: {json.dumps(error_event)}\n\n".encode()
            finally:
                pending_messages = self._cleanup_mid_turn_stream(
                    session_key,
                    drain_pending_messages=completed_normally,
                )
                # PR-A8 / P1-8: best-effort decode for downstream
                # finalization. This runs in `finally` so it must not
                # raise — if the upstream sent invalid bytes mid-stream
                # we surface them as `errors="strict"` would in the
                # success path above, but here we accept the
                # diagnostic-grade fallback so the finalization log
                # line still emits.
                try:
                    if full_sse_bytes and full_sse_truncated:
                        _final_full_sse_data: str = full_sse_bytes.decode("utf-8", errors="replace")
                    else:
                        _final_full_sse_data = (
                            full_sse_bytes.decode("utf-8") if full_sse_bytes else ""
                        )
                except UnicodeDecodeError:
                    logger.warning(
                        f"[{request_id}] Final SSE buffer contained invalid UTF-8; "
                        "downstream finalization will see only the well-formed prefix."
                    )
                    # Find the longest valid UTF-8 prefix via the
                    # incremental decoder; the lossy decoder kwargs
                    # are forbidden in this module per PR-A8 / P1-8.
                    decoder = __import__("codecs").getincrementaldecoder("utf-8")()
                    _final_full_sse_data = decoder.decode(bytes(full_sse_bytes), final=False)
                await self._finalize_stream_response(
                    body=body,
                    provider=provider,
                    outcome_provider=outcome_provider,
                    model=model,
                    request_id=request_id,
                    original_tokens=original_tokens,
                    optimized_tokens=optimized_tokens,
                    tokens_saved=tokens_saved,
                    transforms_applied=transforms_applied,
                    optimization_latency=optimization_latency,
                    stream_state=stream_state,
                    start_time=start_time,
                    tags=tags,
                    pipeline_timing=pipeline_timing,
                    prefix_tracker=prefix_tracker,
                    original_messages=original_messages,
                    injected_memory_text=injected_memory_text,
                    full_sse_data=_final_full_sse_data,
                    full_sse_truncated=full_sse_truncated,
                    parsed_response=parsed_response,
                    client=client,
                    waste_signals=waste_signals,
                    status_code=_stream_outcome_status(
                        upstream_response.status_code,
                        completed_normally or client_left_after_terminal,
                    ),
                    conversation_key=conversation_key,
                    conversation_tokens_saved=conversation_tokens_saved,
                    subscription_tracking=subscription_tracking,
                    savings_measure=savings_measure,
                    deferred_tools_keyed=deferred_tools_keyed,
                )
                # A next turn naming this response keeps this request's arm.
                remember_response_arm_key(stream_state.get("response_id"), output_arm_key)
                if supports_mid_turn_coalescing(client) and pending_messages:
                    pending_event = json.dumps(
                        {"type": "headroom_pending_messages", "messages": pending_messages}
                    )
                    yield f"event: headroom_pending_messages\ndata: {pending_event}\n\n".encode()

        async def _release_upstream_stream() -> None:
            # Guarantee the upstream HTTP/2 stream is released even when the
            # body generator above is never iterated — the client disconnected
            # before Starlette started sending the response body (routine when a
            # harness like Claude Code cancels or supersedes an in-flight turn),
            # so ``generate()`` never entered its own ``aclosing`` and nothing
            # else closes ``upstream_response``. Each such request otherwise
            # leaks one open h2 stream; they accumulate on the pooled upstream
            # connection until it reaches SETTINGS_MAX_CONCURRENT_STREAMS (100)
            # and no new stream can open ("Max outbound streams is 100, 100
            # open"), and the proxy goes unhealthy until restart (#2797).
            # Starlette runs a response's ``background`` task after the body
            # finishes *and* after an early client disconnect, so this fires in
            # both cases. ``aclose()`` is idempotent, so on the normal path —
            # where the generator already closed the stream — this is a no-op.
            with contextlib.suppress(Exception):
                await upstream_response.aclose()

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers=forwarded_headers,
            background=BackgroundTask(_release_upstream_stream),
        )

    async def _stream_response_bedrock(
        self,
        body: dict,
        headers: dict,
        provider: str,
        model: str,
        request_id: str,
        original_tokens: int,
        optimized_tokens: int,
        tokens_saved: int,
        transforms_applied: list[str],
        tags: dict[str, str],
        optimization_latency: float,
        pipeline_timing: dict[str, float] | None = None,
        original_messages: list[dict] | None = None,
        prefix_tracker: Any | None = None,
        optimized_messages: list[dict] | None = None,
        injected_memory_text: InjectedMemory | str | None = None,
        backend: Any | None = None,
        conversation_key: str | None = None,
        conversation_tokens_saved: int | None = None,
    ) -> StreamingResponse:
        """Stream response from Bedrock backend with metrics tracking.

        Translates Bedrock streaming events to Anthropic SSE format.

        ``prefix_tracker``/``optimized_messages`` carry the
        :class:`PrefixCacheTracker` for the session so cache stats from
        this turn update the tracker for the next one — mirrors the
        direct streaming path (``_finalize_stream_response``) and the
        OpenAI-via-backend sibling (``_stream_openai_via_backend``).
        Without this, ``extract_cache_stable_delta()`` always sees no
        previous turn on the Bedrock path and cache mode never compresses
        anything past the first request in a session.
        """
        from fastapi.responses import StreamingResponse

        from headroom.proxy.helpers import MAX_SSE_BUFFER_SIZE
        from headroom.proxy.outcome import RequestOutcome

        # ``backend`` lets the caller serve this one request from somewhere
        # other than the configured backend (see proxy/route_advice.py). None
        # means "the configured one", i.e. what this method always did.
        backend = backend if backend is not None else self.anthropic_backend

        client = classify_client(headers)

        start_time = time.time()

        # Mutable state for the generator. Cache fields mirror the
        # native ``_finalize_stream_response`` shape so the PERF log
        # values match between paths (issue #327).
        stream_state: dict[str, Any] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "ttfb_ms": None,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_creation_ephemeral_5m_input_tokens": 0,
            "cache_creation_ephemeral_1h_input_tokens": 0,
        }
        # Bytes-level mirror of the SSE stream, used only to reconstruct
        # the final assistant message for the prefix tracker once the
        # stream closes (see finally: block below). Not on the hot path
        # for anything the client sees. Bounded by MAX_SSE_BUFFER_SIZE.
        full_sse_bytes = bytearray()
        completed_normally = False
        stream_failed = False
        stream_terminal = False

        async def generate():
            nonlocal completed_normally, stream_failed, stream_terminal
            full_sse_truncated = False
            try:
                assert backend is not None

                # Emit a synthetic ping before the first message_start so that
                # downstream clients (e.g. Claude Code) arm their mid-turn
                # steering / interruptible state.  The Bedrock-to-Anthropic
                # translation layer never produces SSE-level keepalives; we
                # synthesise one here to match the real Anthropic wire format
                # (issue #902).
                yield b"event: ping\ndata: {}\n\n"

                async for event in backend.stream_message(body, headers):
                    if event.event_type == UPSTREAM_ANSWERED:
                        stream_state.setdefault("answer_started_at", time.time())
                        _note_relayed_cache_use(
                            prefix_tracker, stream_state, event.data.get("usage")
                        )
                        continue

                    # Record TTFB on first event
                    if stream_state["ttfb_ms"] is None:
                        stream_state["ttfb_ms"] = (time.time() - start_time) * 1000

                    # Backfill input_tokens on message_start (issue #1132).
                    # LiteLLM/Bedrock streaming never surfaces prompt tokens
                    # (only output_tokens, at the end), so the backend emits
                    # message_start with usage.input_tokens=0. Anthropic clients
                    # (e.g. Claude Code) read input_tokens from message_start and
                    # would otherwise report ~0 input for every request. Inject
                    # the token count Headroom actually sent upstream
                    # (optimized_tokens) when the backend left it unset/zero, so
                    # downstream metrics reflect real usage. A non-zero value
                    # already reported by the backend is preserved untouched.
                    if event.event_type == "message_start" and not event.raw_sse:
                        msg_usage = event.data.setdefault("message", {}).setdefault("usage", {})
                        # A zero with cache usage beside it is a real count: a
                        # fully cached prompt bills only the cache buckets. Only
                        # a bare zero is LiteLLM's unknown placeholder.
                        _cached = any(
                            isinstance(msg_usage.get(k), int) and msg_usage.get(k) > 0
                            for k in ("cache_read_input_tokens", "cache_creation_input_tokens")
                        )
                        if (
                            not msg_usage.get("input_tokens")
                            and not _cached
                            and optimized_tokens > 0
                        ):
                            msg_usage["input_tokens"] = optimized_tokens
                            # The client-bound backfill is Headroom's estimate,
                            # not backend usage: never report it as billed.
                            stream_state["input_tokens_backfilled"] = True

                    # Format as SSE
                    if event.raw_sse:
                        chunk_bytes = event.raw_sse.encode()
                    else:
                        sse_line = f"event: {event.event_type}\ndata: {json.dumps(event.data)}\n\n"
                        chunk_bytes = sse_line.encode()
                    if prefix_tracker is not None and not full_sse_truncated:
                        if append_bounded_sse_bytes(
                            full_sse_bytes, chunk_bytes, MAX_SSE_BUFFER_SIZE
                        ):
                            logger.warning(
                                f"[{request_id}] Bedrock SSE mirror exceeded maximum size "
                                f"({MAX_SSE_BUFFER_SIZE} bytes), disabling response tracking"
                            )
                            full_sse_truncated = True

                    # Track usage from message_start event
                    if event.event_type == "message_start":
                        msg = event.data.get("message", {})
                        usage = msg.get("usage", {})
                        if "input_tokens" in usage:
                            stream_state["input_tokens"] = usage["input_tokens"]
                            if not stream_state.get("input_tokens_backfilled"):
                                stream_state["backend_input_tokens"] = usage["input_tokens"]
                        stream_state["cache_read_input_tokens"] = usage.get(
                            "cache_read_input_tokens", 0
                        )
                        stream_state["cache_creation_input_tokens"] = usage.get(
                            "cache_creation_input_tokens", 0
                        )
                        if _note_cache_counters(stream_state, usage):
                            stream_state["cache_usage_reported"] = True
                        cw_5m, cw_1h = self._extract_anthropic_cache_ttl_metrics(usage)
                        stream_state["cache_creation_ephemeral_5m_input_tokens"] = cw_5m
                        stream_state["cache_creation_ephemeral_1h_input_tokens"] = cw_1h

                    # Track output tokens from message_delta
                    if event.event_type == "message_delta":
                        usage = event.data.get("usage", {})
                        if "output_tokens" in usage:
                            stream_state["output_tokens"] = usage["output_tokens"]
                        if "input_tokens" in usage:
                            stream_state["input_tokens"] = usage["input_tokens"]
                            stream_state["backend_input_tokens"] = usage["input_tokens"]
                        if "cache_read_input_tokens" in usage:
                            stream_state["cache_read_input_tokens"] = usage[
                                "cache_read_input_tokens"
                            ]
                        if "cache_creation_input_tokens" in usage:
                            stream_state["cache_creation_input_tokens"] = usage[
                                "cache_creation_input_tokens"
                            ]
                        if _note_cache_counters(stream_state, usage):
                            stream_state["cache_usage_reported"] = True
                    _note_cache_use(prefix_tracker, stream_state)

                    # Handle errors
                    failed, terminal = _sse_event_outcome(
                        event.event_type, json.dumps(event.data), "anthropic"
                    )
                    stream_failed = stream_failed or failed
                    # The translating backends send message_start before they
                    # call upstream, so only a later event is an answer.
                    if not stream_failed and event.event_type != "message_start":
                        stream_state.setdefault("answer_started_at", time.time())
                    stream_terminal = stream_terminal or terminal
                    if failed:
                        logger.error(f"[{request_id}] Bedrock stream error: {event.data}")
                    # After the bookkeeping: the client may hang up on the terminal event.
                    yield chunk_bytes

                completed_normally = stream_terminal and not stream_failed

            except (GeneratorExit, asyncio.CancelledError) as e:
                # What the backend had received but could no longer relay.
                _note_relayed_cache_use(
                    prefix_tracker, stream_state, getattr(e, "cache_usage", None)
                )
                # A client that hung up after the terminal event got the whole stream.
                completed_normally = stream_terminal and not stream_failed
                raise
            except Exception as e:
                error_message = format_exception_message(e)
                logger.error(f"[{request_id}] Bedrock streaming error: {error_message}")
                error_event = public_errors.anthropic_error_body(
                    public_errors.classify_or_internal(e),
                    request_id=request_id,
                    error_type="api_error",
                )
                yield f"event: error\ndata: {json.dumps(error_event)}\n\n".encode()

            finally:
                total_latency = (time.time() - start_time) * 1000
                _backend_name = backend.name if backend else "anthropic"

                # Update prefix cache tracker for the next turn — mirrors
                # _finalize_stream_response (direct-API streaming path)
                # and _stream_openai_via_backend (OpenAI-via-backend
                # sibling). Run before the outcome funnel so prefix state
                # is consistent regardless of metric path.
                if completed_normally and prefix_tracker is not None:
                    import copy as _copy

                    tracker_messages = (
                        optimized_messages
                        if optimized_messages is not None
                        else body.get("messages", [])
                    )
                    strip_expansion = getattr(self, "_without_proactive_expansion_messages", None)
                    apply_expansion_strip = callable(strip_expansion) and provider == "anthropic"
                    # Strip memory before removing Anthropic expansion blocks:
                    # the verified injection location is against the forwarded
                    # messages, and expansion removal can shift indices onto a
                    # later client quote.
                    forwarded_for_counts = (
                        strip_expansion(tracker_messages)
                        if apply_expansion_strip
                        else tracker_messages
                    )
                    stripped_tracker_messages = strip_injected_memory_for_snapshot(
                        tracker_messages, injected_memory_text
                    )
                    snapshot_ambiguous = stripped_tracker_messages is None
                    if snapshot_ambiguous:
                        tracker_messages = forwarded_for_counts
                    elif apply_expansion_strip:
                        tracker_messages = strip_expansion(stripped_tracker_messages)
                    else:
                        tracker_messages = stripped_tracker_messages
                    next_forwarded = _copy.deepcopy(tracker_messages)
                    next_original = _copy.deepcopy(original_messages or tracker_messages)
                    assistant_messages: list[dict[str, Any]] = []
                    if full_sse_bytes and not full_sse_truncated:
                        parsed = self._parse_sse_to_response(
                            full_sse_bytes.decode("utf-8", errors="replace"), provider
                        )
                        asst_msg = self._assistant_message_from_response_json(parsed)
                        if asst_msg is not None:
                            assistant_messages.append(asst_msg)
                            next_forwarded.append(_copy.deepcopy(asst_msg))
                            next_original.append(_copy.deepcopy(asst_msg))
                    cache_read_tokens = stream_state["cache_read_input_tokens"] or 0
                    cache_write_tokens = stream_state["cache_creation_input_tokens"] or 0
                    key_fingerprint = None
                    if provider == "anthropic" and hasattr(prefix_tracker, "classify_cache_miss"):
                        from headroom.cache.miss_forensics import fingerprint_or_none

                        # A translating backend sends deferred tools eagerly.
                        key_fingerprint = fingerprint_or_none(body, deferred_tools_keyed=True)
                        miss = note_cache_attribution(
                            prefix_tracker.classify_cache_miss(
                                cache_read_tokens=cache_read_tokens,
                                current_forwarded_messages=tracker_messages,
                                key_fingerprint=key_fingerprint,
                                cache_write_tokens=cache_write_tokens,
                                model=model,
                                cache_write_5m_tokens=int(
                                    stream_state.get("cache_creation_ephemeral_5m_input_tokens")
                                    or 0
                                ),
                                cache_write_1h_tokens=int(
                                    stream_state.get("cache_creation_ephemeral_1h_input_tokens")
                                    or 0
                                ),
                            )
                        )
                        if miss.is_miss:
                            logger.info(f"[{request_id}] CACHE-MISS-ATTRIBUTION: {miss.describe()}")
                            await self.metrics.record_cache_miss_attribution(
                                provider, miss.reason, miss, model=model
                            )
                        if snapshot_ambiguous:
                            prefix_tracker.note_unrecorded_key(key_fingerprint)
                    if not snapshot_ambiguous:
                        message_token_counts = message_token_counts_for_stripped_snapshot(
                            prefix_tracker,
                            forwarded_for_counts,
                            injected_memory_text,
                            extra_messages=tuple(assistant_messages),
                        )
                        prefix_tracker.update_from_response(
                            cache_read_tokens=cache_read_tokens,
                            cache_write_tokens=cache_write_tokens,
                            messages=next_forwarded,
                            message_token_counts=message_token_counts,
                            original_messages=next_original,
                            key_fingerprint=key_fingerprint,
                            max_frozen_messages=max_frozen_messages_for_injected_memory(
                                injected_memory_text
                            ),
                            cache_usage_reported=bool(stream_state.get("cache_usage_reported")),
                        )
                else:
                    _note_unreported_cache_use(prefix_tracker, stream_state)

                # Active-compression denominator derived inside
                # ``from_stream`` as ``optimized + saved``. Bedrock
                # doesn't propagate frozen_message_count either — same
                # fallback as the SSE finalizer (#455).
                # Bedrock forwards Anthropic-shape usage: input_tokens is the
                # uncached tail only, cache buckets are disjoint. Only a count
                # the backend itself reported qualifies; the message_start
                # backfill above is Headroom's estimate.
                _bedrock_input = stream_state.get("backend_input_tokens")
                outcome = RequestOutcome.from_stream(
                    body=body,
                    provider=_backend_name,
                    model=model,
                    request_id=request_id,
                    original_tokens=original_tokens,
                    optimized_tokens=optimized_tokens,
                    provider_input_tokens=(
                        billed_input_for_provider(
                            "anthropic",
                            _bedrock_input,
                            cache_read=stream_state["cache_read_input_tokens"],
                            cache_write=stream_state["cache_creation_input_tokens"],
                        )
                        if isinstance(_bedrock_input, int)
                        else 0
                    ),
                    output_tokens=stream_state["output_tokens"],
                    tokens_saved=tokens_saved,
                    transforms_applied=transforms_applied,
                    total_latency_ms=total_latency,
                    overhead_ms=optimization_latency,
                    tags=tags,
                    client=client,
                    status_code=_stream_outcome_status(200, completed_normally),
                    log_full_messages=getattr(self.config, "log_full_messages", False),
                    cache_read_tokens=stream_state["cache_read_input_tokens"],
                    cache_write_tokens=stream_state["cache_creation_input_tokens"],
                    cache_write_5m_tokens=stream_state["cache_creation_ephemeral_5m_input_tokens"],
                    cache_write_1h_tokens=stream_state["cache_creation_ephemeral_1h_input_tokens"],
                    # The reported tail completes the cache mix, so a crossing
                    # is judged on the whole billed prompt, not its cached part.
                    uncached_input_tokens=(
                        max(_bedrock_input, 0) if isinstance(_bedrock_input, int) else 0
                    ),
                    ttfb_ms=stream_state["ttfb_ms"] or 0,
                    pipeline_timing=pipeline_timing,
                    original_messages=original_messages,
                    conversation_key=conversation_key,
                    conversation_tokens_saved=conversation_tokens_saved,
                )
                await self._record_request_outcome(outcome)

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
        )

    async def _stream_openai_via_backend(
        self,
        body: dict,
        headers: dict,
        model: str,
        request_id: str,
        start_time: float,
        original_tokens: int,
        optimized_tokens: int,
        tokens_saved: int,
        transforms_applied: list[str],
        tags: dict[str, str],
        optimization_latency: float,
        pipeline_timing: dict[str, float] | None = None,
        waste_signals: dict[str, int] | None = None,
        prefix_tracker: Any | None = None,
        optimized_messages: list[dict] | None = None,
        original_messages: list[dict] | None = None,
        injected_memory_text: InjectedMemory | str | None = None,
        backend: Any | None = None,
        conversation_key: str | None = None,
        conversation_tokens_saved: int | None = None,
    ) -> StreamingResponse:
        """Stream OpenAI chat completion response from backend.

        Routes stream:true requests through the backend's
        ``stream_openai_message()``, yielding SSE events to the client.
        Buffers chunk bytes into ``stream_state["sse_buffer"]`` and
        incrementally drains complete events via
        :meth:`_parse_sse_usage_from_buffer` so the final usage frame
        (LiteLLM/OpenAI emits this only when the request included
        ``stream_options.include_usage=true``) yields ``prompt_tokens``,
        ``completion_tokens``, and
        ``prompt_tokens_details.cached_tokens``. OpenAI exposes no
        separate cache-write counter, so the write portion is inferred
        via :func:`_infer_openai_cache_write_tokens`. Memory stays O(1)
        because the buffer-parser consumes whole events as they arrive.

        ``prefix_tracker``/``optimized_messages`` carry the
        :class:`PrefixCacheTracker` for the session so cache stats from
        the FINAL usage frame can update the tracker for the next turn
        — mirroring the direct streaming path
        (``_stream_response``/``_finalize_stream_response``).
        ``original_messages`` is the immutable pre-transform client
        snapshot for the same update: the tracker must record what the
        client SENT as its ``last_original_messages``, not what we
        forwarded, or next turn's overlay never matches the client
        prefix and cannot replay the cached bytes.

        NOTE: CCR request-level intercept on the streaming path is
        intentionally OUT OF SCOPE. Mirrors the Anthropic streaming
        path, which also does not buffer-and-rewrite mid-stream — doing
        so would require buffering the full response and would kill the
        streaming benefit. We do still record CCR retrieval feedback
        (cheap) for TOIN learning.
        """
        from fastapi.responses import StreamingResponse

        from headroom.proxy.handlers.openai import _infer_openai_cache_write_tokens
        from headroom.proxy.helpers import MAX_SSE_BUFFER_SIZE
        from headroom.proxy.outcome import RequestOutcome

        # ``backend`` lets the caller serve this one request from somewhere
        # other than the configured backend (see proxy/route_advice.py). None
        # means "the configured one", i.e. what this method always did.
        backend = backend if backend is not None else self.anthropic_backend
        assert backend is not None
        client = classify_client(headers)

        async def generate():
            stream_state: dict[str, Any] = {
                "sse_buffer": bytearray(),
                "input_tokens": None,
                "output_tokens": None,
                "cache_read_input_tokens": None,
                "cache_creation_input_tokens": None,
            }
            # Bytes-level mirror of the SSE stream so we can parse the
            # final response shape for CCR feedback after the stream
            # closes (cheap, no buffering of in-flight chunks back to
            # the client). Bounded by MAX_SSE_BUFFER_SIZE.
            full_sse_bytes = bytearray()
            full_sse_truncated = False
            completed_normally = False
            stream_failed = False

            # Usage frames are cumulative snapshots of the same turn: each one
            # supersedes the last, so an absent field keeps its earlier value
            # and an explicit zero replaces it.
            def _absorb(usage: dict[str, int] | None) -> None:
                if not usage:
                    return
                for key in (
                    "input_tokens",
                    "output_tokens",
                    "cache_read_input_tokens",
                    "cache_creation_input_tokens",
                ):
                    if key in usage:
                        stream_state[key] = usage[key]

            try:
                async for sse_chunk in backend.stream_openai_message(body, headers):
                    if not isinstance(sse_chunk, (str, bytes)):  # UPSTREAM_ANSWERED
                        _note_relayed_cache_use(
                            prefix_tracker, stream_state, sse_chunk.data.get("usage")
                        )
                        continue
                    chunk_bytes = sse_chunk.encode() if isinstance(sse_chunk, str) else sse_chunk
                    stream_state["sse_buffer"].extend(chunk_bytes)
                    if not full_sse_truncated and append_bounded_sse_bytes(
                        full_sse_bytes, chunk_bytes, MAX_SSE_BUFFER_SIZE
                    ):
                        logger.warning(
                            f"[{request_id}] Backend SSE mirror exceeded maximum size "
                            f"({MAX_SSE_BUFFER_SIZE} bytes), disabling CCR response tracking"
                        )
                        full_sse_truncated = True
                    _absorb(self._parse_sse_usage_from_buffer(stream_state, "openai"))
                    _note_cache_use(prefix_tracker, stream_state)
                    if not stream_state.get("stream_failed"):
                        stream_state.setdefault("answer_started_at", time.time())
                    yield chunk_bytes
                stream_failed = stream_state.get("stream_failed", False)
                completed_normally = (
                    stream_state.get("stream_terminal", False) and not stream_failed
                )
            except (GeneratorExit, asyncio.CancelledError) as e:
                _note_relayed_cache_use(
                    prefix_tracker, stream_state, getattr(e, "cache_usage", None)
                )
                # A client that hung up after the terminal event got the whole stream.
                stream_failed = stream_state.get("stream_failed", False)
                completed_normally = (
                    stream_state.get("stream_terminal", False) and not stream_failed
                )
                raise
            except Exception as e:
                logger.error(f"[{request_id}] Backend streaming error: {e}")
                error_data = public_errors.openai_error_body(
                    public_errors.classify_or_internal(e),
                    request_id=request_id,
                    error_type="api_error",
                )
                yield f"data: {json.dumps(error_data)}\n\n".encode()
                yield b"data: [DONE]\n\n"
            finally:
                # A residual buffer without an SSE terminator is an
                # incomplete event. Complete usage frames were parsed in
                # the read loop; never synthesize ``\n\n`` here, because
                # that can make partial UTF-8 look like a complete event.
                buf = stream_state["sse_buffer"]
                if len(buf) > 0:
                    buf.clear()

                # Mirror the non-streaming sibling (``_extract_responses_usage``
                # in handlers/openai.py): only infer cache metrics when
                # upstream actually reported a usage frame. Otherwise the
                # proxy-side ``optimized_tokens`` would masquerade as a
                # cache write — wrong, and indistinguishable from a real
                # hit-rate-zero call in the dashboard.
                upstream_input = stream_state["input_tokens"]
                output_tokens = stream_state["output_tokens"] or 0
                cache_read_tokens = stream_state["cache_read_input_tokens"] or 0
                # Prefer authoritative cache_creation_input_tokens from
                # Bedrock/Anthropic shape when present. Fall back to
                # inferring write count from total - read for OpenAI
                # shape (which has no separate write counter).
                # None means "not reported"; an explicit 0 is a reported zero
                # and must not fall through to the inferred branch.
                reported_write = stream_state.get("cache_creation_input_tokens")
                cache_creation_input_tokens = reported_write or 0
                if upstream_input is None:
                    cache_write_tokens = 0
                    uncached_input_tokens = 0
                    cache_inferred = False
                elif reported_write is not None:
                    cache_write_tokens = cache_creation_input_tokens
                    uncached_input_tokens = max(
                        upstream_input - cache_read_tokens - cache_write_tokens, 0
                    )
                    cache_inferred = False
                else:
                    cache_write_tokens = _infer_openai_cache_write_tokens(
                        upstream_input, cache_read_tokens
                    )
                    uncached_input_tokens = max(upstream_input - cache_read_tokens, 0)
                    cache_inferred = True

                # Update prefix cache tracker for the next turn — mirrors
                # the non-streaming sibling. Done before outcome funnel
                # so prefix state is consistent regardless of metric
                # path.
                if completed_normally and prefix_tracker is not None:
                    tracker_messages = (
                        optimized_messages
                        if optimized_messages is not None
                        else body.get("messages", [])
                    )
                    forwarded_for_counts = tracker_messages
                    stripped_tracker_messages = strip_injected_memory_for_snapshot(
                        tracker_messages, injected_memory_text
                    )
                    if stripped_tracker_messages is not None:
                        message_token_counts = message_token_counts_for_stripped_snapshot(
                            prefix_tracker, forwarded_for_counts, injected_memory_text
                        )
                        prefix_tracker.update_from_response(
                            cache_read_tokens=cache_read_tokens,
                            cache_write_tokens=cache_write_tokens,
                            messages=stripped_tracker_messages,
                            message_token_counts=message_token_counts,
                            original_messages=original_messages,
                            max_frozen_messages=max_frozen_messages_for_injected_memory(
                                injected_memory_text
                            ),
                            # Both counters, or a lone read (OpenAI has no write
                            # counter) would claim a cold cache.
                            cache_usage_reported=(
                                stream_state.get("cache_read_input_tokens") is not None
                                and stream_state.get("cache_creation_input_tokens") is not None
                            ),
                        )
                else:
                    _note_unreported_cache_use(prefix_tracker, stream_state)

                # CCR Feedback: record headroom_retrieve tool calls so
                # TOIN learns which fields matter. Streaming path can't
                # do request-level intercept (would require buffering
                # the full stream), so we just close the feedback loop.
                if (
                    self.config.ccr_inject_tool
                    and len(full_sse_bytes) > 0
                    and not full_sse_truncated
                ):
                    try:
                        full_sse_data = full_sse_bytes.decode("utf-8", errors="replace")
                        self._record_ccr_feedback_from_openai_sse(full_sse_data, request_id)
                    except Exception as e:
                        logger.debug(
                            f"[{request_id}] CCR feedback recording (openai stream) failed: {e}"
                        )

                total_latency = (time.time() - start_time) * 1000
                # Active-compression denominator for backend-routed
                # streaming. No per-message live-zone tracking is wired
                # for this path yet (see the non-streaming sibling in
                # openai.py for the same caveat), so use the full pre-
                # comp request size. This keeps active_savings_percent
                # in sync with proxy_savings_percent for this provider
                # instead of collapsing the dashboard headline to 0%.
                outcome = RequestOutcome.from_stream(
                    body=body,
                    provider=backend.name,
                    model=model,
                    request_id=request_id,
                    original_tokens=original_tokens,
                    optimized_tokens=optimized_tokens,
                    # OpenAI-shape usage from the backend: the headline figure
                    # already includes cached tokens (cache_write above is
                    # subtracted from it, not added).
                    provider_input_tokens=(
                        upstream_input if isinstance(upstream_input, int) else 0
                    ),
                    output_tokens=output_tokens,
                    tokens_saved=tokens_saved,
                    transforms_applied=transforms_applied,
                    total_latency_ms=total_latency,
                    overhead_ms=optimization_latency,
                    tags=tags,
                    client=client,
                    status_code=_stream_outcome_status(200, completed_normally),
                    log_full_messages=getattr(self.config, "log_full_messages", False),
                    cache_read_tokens=cache_read_tokens,
                    cache_write_tokens=cache_write_tokens,
                    uncached_input_tokens=uncached_input_tokens,
                    cache_inferred=cache_inferred,
                    pipeline_timing=pipeline_timing,
                    waste_signals=waste_signals,
                    conversation_key=conversation_key,
                    conversation_tokens_saved=conversation_tokens_saved,
                )
                await self._record_request_outcome(outcome)

                if tokens_saved > 0:
                    logger.info(
                        f"[{request_id}] {safe_id(model)}: {original_tokens:,} → {optimized_tokens:,} "
                        f"(saved {tokens_saved:,} tokens) via {backend.name} [stream]"
                    )

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
        )
