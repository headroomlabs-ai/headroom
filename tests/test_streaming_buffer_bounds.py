"""Regression tests for A2-1/A2-2 streaming buffer bounds.

A2-1: the full-stream SSE mirror kept growing past MAX_SSE_BUFFER_SIZE.
A2-2: unterminated SSE events were rescanned from offset 0 on every chunk and
kept buffered without a per-event cap.
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from headroom.proxy.handlers.streaming import StreamingMixin
from headroom.proxy.sse_byte_buffer_policy import parse_sse_events_from_byte_buffer

_SCAN_OVERLAP = len(b"\r\n\r\n") - 1


class _Handler(StreamingMixin):
    config = SimpleNamespace(ccr_inject_tool=False)
    anthropic_backend = None


def test_parse_sse_events_scans_incrementally(monkeypatch: pytest.MonkeyPatch) -> None:
    import headroom.proxy.sse_byte_buffer_policy as policy

    starts: list[int] = []
    original = policy.find_sse_event_terminator

    def tracking_find(buf: bytearray, start: int = 0) -> tuple[int, int] | None:
        starts.append(start)
        return original(buf, start)

    monkeypatch.setattr(policy, "find_sse_event_terminator", tracking_find)

    handler = _Handler()
    state: dict[str, object] = {"sse_buffer": bytearray()}
    buf = state["sse_buffer"]
    assert isinstance(buf, bytearray)
    for _ in range(5):
        buf.extend(b"x" * 64)
        assert handler._parse_sse_usage_from_buffer(state, "openai") is None

    assert len(starts) == 5
    assert starts[0] == 0
    assert starts[1] > 0
    assert all(start > 0 for start in starts[1:])
    assert starts[-1] >= 64 * 4 - _SCAN_OVERLAP


@pytest.mark.parametrize("terminator", [b"\n\n", b"\r\n\r\n", b"\r\r"])
def test_parse_sse_events_preserves_terminator_split_across_chunks(
    terminator: bytes,
) -> None:
    state: dict[str, object] = {}
    buf = bytearray(b'data: {"ok": tru')
    assert parse_sse_events_from_byte_buffer(buf, state, max_event_size=64) == []
    buf.extend(b"e}")
    assert parse_sse_events_from_byte_buffer(buf, state, max_event_size=64) == []
    for index, byte in enumerate(terminator):
        buf.append(byte)
        events = parse_sse_events_from_byte_buffer(buf, state, max_event_size=64)
        if index == len(terminator) - 1:
            assert events == [(None, '{"ok": true}')]
        else:
            assert events == []


@pytest.mark.parametrize(
    "parts",
    [[11], [8, 3], [8, 1, 2], [9, 2], [10, 1]],
)
def test_parse_sse_events_split_terminator_boundary_is_chunk_invariant(
    parts: list[int],
) -> None:
    payload = b"data: b\r\n\r\n"
    assert len(payload) == 11
    state: dict[str, object] = {}
    buf = bytearray()
    events: list[tuple[str | None, str]] = []
    offset = 0
    for size in parts:
        buf.extend(payload[offset : offset + size])
        offset += size
        events.extend(parse_sse_events_from_byte_buffer(buf, state, max_event_size=8))
    assert offset == len(payload)
    assert events == [(None, "b")]


@pytest.mark.parametrize(
    "parts",
    [[12], [8, 4], [8, 3, 1], [9, 3], [10, 2], [10, 1, 1]],
)
def test_parse_sse_events_at_cap_with_split_terminator(parts: list[int]) -> None:
    payload = b"data: bb\r\n\r\n"
    assert len(payload) == 12
    state: dict[str, object] = {}
    buf = bytearray()
    events: list[tuple[str | None, str]] = []
    offset = 0
    for size in parts:
        buf.extend(payload[offset : offset + size])
        offset += size
        events.extend(parse_sse_events_from_byte_buffer(buf, state, max_event_size=8))
    assert offset == len(payload)
    assert events == [(None, "bb")]


def test_parse_sse_events_caps_unterminated_event_and_resumes_after_terminator(
    caplog: pytest.LogCaptureFixture,
) -> None:
    state: dict[str, object] = {}
    buf = bytearray(b"data: " + b"x" * 200)
    with caplog.at_level(logging.WARNING, logger="headroom.proxy.sse_byte_buffer_policy"):
        assert parse_sse_events_from_byte_buffer(buf, state, max_event_size=64) == []
    assert len(buf) <= _SCAN_OVERLAP
    assert state["oversized_events_dropped"] == 1
    assert any("oversized unterminated event" in r.getMessage() for r in caplog.records)

    buf.extend(b"\n\n" + b'data: {"usage": {"output_tokens": 5}}\n\n')
    assert parse_sse_events_from_byte_buffer(buf, state, max_event_size=64) == [
        (None, '{"usage": {"output_tokens": 5}}')
    ]


def test_parse_sse_events_drops_complete_oversized_event_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    state: dict[str, object] = {}
    huge = b"data: " + b"x" * 100 + b"\n\n"
    following = b'data: {"usage": {"output_tokens": 5}}\n\n'
    buf = bytearray(huge + following)
    with caplog.at_level(logging.WARNING, logger="headroom.proxy.sse_byte_buffer_policy"):
        events = parse_sse_events_from_byte_buffer(buf, state, max_event_size=64)
    assert events == [(None, '{"usage": {"output_tokens": 5}}')]
    assert state["oversized_events_dropped"] == 1
    assert any("oversized complete event" in r.getMessage() for r in caplog.records)


def test_sse_usage_parser_keeps_large_complete_event_under_telemetry_cap() -> None:
    handler = _Handler()
    large_text = "x" * (1024 * 1024 + 4096)
    payload = {
        "type": "response.completed",
        "response": {
            "id": "resp_large",
            "usage": {"input_tokens": 10, "output_tokens": 3, "output_text": large_text},
        },
    }
    wire = f"data: {json.dumps(payload)}\n\n".encode()
    state: dict[str, object] = {
        "sse_buffer": bytearray(wire),
        "sse_dialect": "responses",
    }

    assert handler._parse_sse_usage_from_buffer(state, "openai") == {
        "input_tokens": 10,
        "output_tokens": 3,
    }
    assert state["stream_terminal"] is True
    assert state["sse_scan_state"].get("oversized_events_dropped") is None


def test_sse_usage_parser_drops_complete_oversized_event_with_counter(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import headroom.proxy.helpers as helpers

    monkeypatch.setattr(helpers, "MAX_SSE_BUFFER_SIZE", 64)
    handler = _Handler()
    state: dict[str, object] = {
        "sse_buffer": bytearray(),
        "sse_dialect": "anthropic",
    }
    buf = state["sse_buffer"]
    assert isinstance(buf, bytearray)
    huge = (
        b'data: {"type":"message_delta","usage":{"output_tokens":77},"pad":"'
        + b"x" * 100
        + b'"}\n\n'
    )
    buf.extend(huge + b'data: {"type":"message_delta","usage":{"output_tokens":11}}\n\n')
    with caplog.at_level(logging.WARNING, logger="headroom.proxy.sse_byte_buffer_policy"):
        usage = handler._parse_sse_usage_from_buffer(state, "anthropic")
    assert usage == {"output_tokens": 11}
    assert state["sse_scan_state"]["oversized_events_dropped"] == 1
    assert any("oversized complete event" in r.getMessage() for r in caplog.records)


def test_buffered_ccr_reconstructs_large_openai_delta_event() -> None:
    from headroom.ccr.response_handler import CCRResponseHandler, StreamingCCRHandler

    content = "x" * (10 * 1024 * 1024)
    big_event = {
        "id": "chatcmpl_large",
        "model": "gpt-4o",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}}],
    }
    finish_event = {
        "id": "chatcmpl_large",
        "model": "gpt-4o",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    wire = (
        f"data: {json.dumps(big_event)}\n\n".encode()
        + f"data: {json.dumps(finish_event)}\n\n".encode()
        + b"data: [DONE]\n\n"
    )
    handler = StreamingCCRHandler(CCRResponseHandler(), provider="openai")

    parsed = handler._parse_sse_stream(wire)

    choice = parsed["choices"][0]
    assert choice["message"]["content"] == content
    assert choice["finish_reason"] == "stop"


def test_memory_tool_stream_filter_scans_incrementally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import headroom.proxy.memory_tool_stream as memory_tool_stream

    starts: list[int] = []
    original = memory_tool_stream.find_sse_event_terminator

    def tracking_find(buf: bytearray, start: int = 0) -> tuple[int, int] | None:
        starts.append(start)
        return original(buf, start)

    monkeypatch.setattr(memory_tool_stream, "find_sse_event_terminator", tracking_find)
    flt = memory_tool_stream.MemoryToolStreamFilter(frozenset())
    flt.feed(b"x" * 64)
    flt.feed(b"x" * 64)

    assert len(starts) == 2
    assert starts[0] == 0
    assert starts[1] > 0


def test_retrieval_stream_filter_scans_incrementally(monkeypatch: pytest.MonkeyPatch) -> None:
    from headroom.proxy import retrieval_stream

    starts: list[int] = []
    original = retrieval_stream.find_sse_event_terminator

    def counting(buf: bytearray, start: int = 0) -> tuple[int, int] | None:
        starts.append(start)
        return original(buf, start)

    monkeypatch.setattr(retrieval_stream, "find_sse_event_terminator", counting)
    filt = retrieval_stream.ChatRetrievalFilter()
    for _ in range(3):
        assert filt.feed(b"data: " + b"x" * 1000) == []

    assert starts == [0, 1003, 2009]


def test_context_guard_scans_incrementally(monkeypatch: pytest.MonkeyPatch) -> None:
    import headroom.proxy.context_guard as context_guard

    starts: list[int] = []
    original = context_guard.find_sse_event_terminator

    def tracking_find(buf: bytearray, start: int = 0) -> tuple[int, int] | None:
        starts.append(start)
        return original(buf, start)

    monkeypatch.setattr(context_guard, "find_sse_event_terminator", tracking_find)
    guard = context_guard.StreamUsageGuard(believed_limit=100_000, effective_limit=100_000)
    guard.feed(b"x" * 64)
    guard.feed(b"x" * 64)

    assert len(starts) == 2
    assert starts[0] == 0
    assert starts[1] > 0


def test_sse_usage_parser_caps_oversized_event_until_terminator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import headroom.proxy.helpers as helpers

    monkeypatch.setattr(helpers, "MAX_SSE_BUFFER_SIZE", 64)
    handler = _Handler()
    state: dict[str, object] = {"sse_buffer": bytearray()}
    buf = state["sse_buffer"]
    assert isinstance(buf, bytearray)

    oversized = b'data: {"type":"message_delta","usage":{"output_tokens":77}}\n' + b"x" * 256
    buf.extend(oversized)
    assert handler._parse_sse_usage_from_buffer(state, "anthropic") is None
    assert len(buf) <= 64

    # The first terminator closes the oversized event; it is dropped, not
    # parsed, and parsing resumes for events after it.
    buf.extend(b"\n\n")
    assert handler._parse_sse_usage_from_buffer(state, "anthropic") is None
    buf.extend(b'data: {"type":"message_delta","usage":{"output_tokens":11}}\n\n')
    assert handler._parse_sse_usage_from_buffer(state, "anthropic") == {"output_tokens": 11}


def _delta_event(text: str, pad: int = 0) -> bytes:
    payload = {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": text + "z" * pad},
    }
    return f"event: content_block_delta\ndata: {json.dumps(payload)}\n\n".encode()


def _make_direct_proxy(
    chunks: list[bytes],
    *,
    finalize_mock: bool = True,
    error_after: Exception | None = None,
) -> object:
    from headroom.proxy.server import HeadroomProxy

    proxy = object.__new__(HeadroomProxy)
    proxy.http_client = MagicMock(spec=httpx.AsyncClient)
    proxy.metrics = MagicMock()
    proxy.metrics.record_request = AsyncMock(return_value=None)
    proxy.metrics.record_failed = AsyncMock(return_value=None)
    proxy.cost_tracker = MagicMock()
    proxy.cost_tracker.estimate_cost.return_value = 0.0
    proxy.stats = {
        "requests_total": 0,
        "requests_optimized": 0,
        "tokens": {"original": 0, "optimized": 0, "saved": 0},
        "cost": {"total_usd": 0, "savings_usd": 0},
        "errors": 0,
        "active_requests": 0,
        "requests_per_model": {},
    }
    proxy._config = MagicMock()
    proxy._config.ccr_inject_tool = False
    proxy._config.retry_max_attempts = 1
    proxy.config = proxy._config
    proxy.memory_handler = None
    if finalize_mock:
        proxy._finalize_stream_response = AsyncMock(return_value=None)

    response = MagicMock()
    response.headers = httpx.Headers({"content-type": "text/event-stream"})
    response.status_code = 200

    async def aiter_bytes() -> object:
        for chunk in chunks:
            yield chunk
        if error_after is not None:
            raise error_after

    response.aiter_bytes = aiter_bytes
    response.aclose = AsyncMock()
    proxy.http_client.build_request = MagicMock(return_value=MagicMock())
    proxy.http_client.send = AsyncMock(return_value=response)
    return proxy


async def _consume_direct(proxy: object, *, prefix_tracker: object) -> bytes:
    result = await proxy._stream_response(
        url="https://api.anthropic.com/v1/messages",
        headers={"x-api-key": "sk-test"},
        body={
            "model": "claude-test",
            "max_tokens": 100,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        },
        provider="anthropic",
        model="claude-test",
        request_id="test-stream-bounds",
        original_tokens=10,
        optimized_tokens=10,
        tokens_saved=0,
        transforms_applied=[],
        tags={},
        optimization_latency=0.0,
        prefix_tracker=prefix_tracker,
    )
    return b"".join([chunk async for chunk in result.body_iterator])


@pytest.mark.asyncio
async def test_direct_stream_bounds_full_sse_mirror(monkeypatch: pytest.MonkeyPatch) -> None:
    import headroom.proxy.helpers as helpers

    head = _delta_event("HEAD_MARKER")
    filler = _delta_event("FILLER", pad=60)
    tail = _delta_event("TAIL_MARKER")
    cap = len(head) + len(filler) + len(tail) - 10
    assert len(head) + len(filler) <= cap < len(head) + len(filler) + len(tail)
    monkeypatch.setattr(helpers, "MAX_SSE_BUFFER_SIZE", cap)

    proxy = _make_direct_proxy([head, filler, tail])
    proxy._config.ccr_inject_tool = True
    proxy._parse_sse_to_response = MagicMock(return_value=None)
    tracker = MagicMock()
    tracker.classify_cache_miss.return_value = SimpleNamespace(is_miss=False)

    await _consume_direct(proxy, prefix_tracker=tracker)

    kwargs = proxy._finalize_stream_response.await_args.kwargs
    full_sse_data = kwargs["full_sse_data"]
    assert len(full_sse_data.encode("utf-8")) <= cap
    assert kwargs["full_sse_truncated"] is True
    assert "HEAD_MARKER" in full_sse_data
    assert "TAIL_MARKER" in full_sse_data
    proxy._parse_sse_to_response.assert_not_called()


class _RecordingTracker:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def update_from_response(self, **kwargs: object) -> None:
        self.calls.append(kwargs)


@pytest.mark.asyncio
async def test_direct_stream_real_finalizer_skips_parse_when_truncated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import headroom.proxy.helpers as helpers

    head = _delta_event("HEAD_MARKER")
    filler = _delta_event("FILLER", pad=60)
    tail = _delta_event("TAIL_MARKER")
    stop = b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
    cap = len(head) + len(filler) + len(tail) - 10
    monkeypatch.setattr(helpers, "MAX_SSE_BUFFER_SIZE", cap)

    proxy = _make_direct_proxy([head, filler, tail, stop], finalize_mock=False)
    proxy._record_request_outcome = AsyncMock(return_value=None)
    proxy._parse_sse_to_response = MagicMock(
        return_value={"type": "message", "content": [{"type": "text", "text": "WRONG"}]}
    )
    tracker = _RecordingTracker()

    await _consume_direct(proxy, prefix_tracker=tracker)

    proxy._parse_sse_to_response.assert_not_called()
    proxy._record_request_outcome.assert_awaited_once()
    outcome = proxy._record_request_outcome.await_args.args[0]
    assert outcome.status_code == 200
    assert len(tracker.calls) == 1
    assert all(message.get("role") != "assistant" for message in tracker.calls[0]["messages"])


@pytest.mark.asyncio
async def test_direct_stream_failure_finalizes_after_truncation(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import headroom.proxy.helpers as helpers

    head = _delta_event("HEAD_MARKER")
    filler = _delta_event("FILLER", pad=60)
    tail = _delta_event("TAIL_MARKER")
    cap = len(head) + len(filler) + len(tail) - 10
    monkeypatch.setattr(helpers, "MAX_SSE_BUFFER_SIZE", cap)

    proxy = _make_direct_proxy(
        [head, filler, tail],
        finalize_mock=False,
        error_after=RuntimeError("upstream boom"),
    )
    proxy._record_request_outcome = AsyncMock(return_value=None)
    proxy._parse_sse_to_response = MagicMock(return_value=None)
    tracker = _RecordingTracker()

    with caplog.at_level(logging.WARNING, logger="headroom.proxy"):
        raw = await _consume_direct(proxy, prefix_tracker=tracker)

    assert b"event: error" in raw
    assert any(
        "Full-stream SSE buffer exceeded" in record.getMessage()
        and "test-stream-bounds" in record.getMessage()
        for record in caplog.records
    )
    proxy._parse_sse_to_response.assert_not_called()
    proxy._record_request_outcome.assert_awaited_once()
    outcome = proxy._record_request_outcome.await_args.args[0]
    assert outcome.status_code == 502


class _BedrockBackend:
    name = "bedrock"

    def __init__(self, events: list[SimpleNamespace]) -> None:
        self._events = events

    async def stream_message(self, body: dict, headers: dict) -> object:
        for event in self._events:
            yield event


def _bedrock_events() -> list[SimpleNamespace]:
    events: list[SimpleNamespace] = []
    for index in range(8):
        text = "HEAD_MARKER" if index == 0 else ("TAIL_MARKER" if index == 7 else "z" * 40)
        data = {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": text},
        }
        events.append(
            SimpleNamespace(
                event_type="content_block_delta",
                data=data,
                raw_sse=f"event: content_block_delta\ndata: {json.dumps(data)}\n\n",
            )
        )
    stop = {"type": "message_stop"}
    events.append(
        SimpleNamespace(
            event_type="message_stop",
            data=stop,
            raw_sse=f"event: message_stop\ndata: {json.dumps(stop)}\n\n",
        )
    )
    return events


@pytest.mark.asyncio
async def test_bedrock_stream_bounds_full_sse_mirror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import headroom.proxy.helpers as helpers

    monkeypatch.setattr(helpers, "MAX_SSE_BUFFER_SIZE", 128)
    backend = _BedrockBackend(_bedrock_events())
    handler = _Handler()
    handler._extract_anthropic_cache_ttl_metrics = lambda usage: (0, 0)
    handler._record_request_outcome = AsyncMock(return_value=None)
    handler._parse_sse_to_response = MagicMock(return_value=None)
    handler._assistant_message_from_response_json = MagicMock(return_value=None)
    tracker = MagicMock(spec=["update_from_response"])
    tracker.update_from_response = MagicMock()

    response = await handler._stream_response_bedrock(
        body={"messages": []},
        headers={},
        provider="anthropic",
        model="m",
        request_id="rid-bedrock",
        original_tokens=0,
        optimized_tokens=0,
        tokens_saved=0,
        transforms_applied=[],
        tags={},
        optimization_latency=0.0,
        backend=backend,
        prefix_tracker=tracker,
    )
    async for _ in response.body_iterator:
        pass

    handler._parse_sse_to_response.assert_not_called()
    tracker.update_from_response.assert_called_once()
    handler._record_request_outcome.assert_awaited_once()


@pytest.mark.asyncio
async def test_truncated_bedrock_stream_still_strips_injected_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dropped response mirror must not put recalled memory in the replay snapshot."""
    import headroom.proxy.helpers as helpers
    from headroom.proxy.memory_scope import capture_injected_memory

    monkeypatch.setattr(helpers, "MAX_SSE_BUFFER_SIZE", 128)
    handler = _Handler()
    handler._extract_anthropic_cache_ttl_metrics = lambda usage: (0, 0)
    handler._record_request_outcome = AsyncMock(return_value=None)
    tracker = _RecordingTracker()
    client_messages = [{"role": "user", "content": "hi"}]
    forwarded = [{"role": "user", "content": "hi\n\nRECALLED_MEMORY"}]

    response = await handler._stream_response_bedrock(
        body={"messages": forwarded},
        headers={},
        provider="anthropic",
        model="m",
        request_id="rid-bedrock-memory",
        original_tokens=0,
        optimized_tokens=0,
        tokens_saved=0,
        transforms_applied=[],
        tags={},
        optimization_latency=0.0,
        backend=_BedrockBackend(_bedrock_events()),
        prefix_tracker=tracker,
        original_messages=client_messages,
        injected_memory_text=capture_injected_memory(client_messages, forwarded, "RECALLED_MEMORY"),
    )
    async for _ in response.body_iterator:
        pass

    assert len(tracker.calls) == 1
    assert tracker.calls[0]["messages"] == client_messages
    assert tracker.calls[0]["original_messages"] == client_messages


class _OpenAIBackend:
    name = "openai"

    def __init__(self, chunks: list[str]) -> None:
        self._chunks = chunks

    async def stream_openai_message(self, body: dict, headers: dict) -> object:
        for chunk in self._chunks:
            yield chunk


@pytest.mark.asyncio
async def test_openai_backend_stream_bounds_full_sse_mirror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import headroom.proxy.helpers as helpers

    monkeypatch.setattr(helpers, "MAX_SSE_BUFFER_SIZE", 128)
    chunks = [
        f'data: {{"choices":[{{"delta":{{"content":"{"HEAD_MARKER" if i == 0 else "z" * 40}"}}}}]}}\n\n'
        for i in range(8)
    ]
    chunks[-1] = 'data: {"choices":[{"delta":{"content":"TAIL_MARKER"}}]}\n\n'
    chunks.append('data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2}}\n\n')
    chunks.append("data: [DONE]\n\n")
    assert sum(len(c) for c in chunks) > 128

    backend = _OpenAIBackend(chunks)
    handler = _Handler()
    handler.config = SimpleNamespace(ccr_inject_tool=True)
    handler._record_request_outcome = AsyncMock(return_value=None)
    handler._record_ccr_feedback_from_openai_sse = MagicMock()

    response = await handler._stream_openai_via_backend(
        {"messages": []},
        {},
        "m",
        "rid-openai",
        0.0,
        0,
        0,
        0,
        [],
        {},
        0.0,
        backend=backend,
    )
    async for _ in response.body_iterator:
        pass

    handler._record_ccr_feedback_from_openai_sse.assert_not_called()
    handler._record_request_outcome.assert_awaited_once()


class _FakeRequest:
    method = "POST"
    headers = {"content-type": "application/json"}
    url = SimpleNamespace(path="/v1/chat/completions", query="")


@pytest.mark.asyncio
async def test_openai_streaming_passthrough_drops_oversized_event_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import headroom.proxy.helpers as helpers
    from headroom.proxy.server import HeadroomProxy

    monkeypatch.setattr(helpers, "MAX_SSE_BUFFER_SIZE", 64)
    oversized = b'data: {"usage":{"prompt_tokens":77,"completion_tokens":5}}\n' + b"x" * 200
    chunks = [
        oversized,
        b"\n\n",
        b'data: {"usage":{"prompt_tokens":7,"completion_tokens":3}}\n\n',
        b"data: [DONE]\n\n",
    ]
    upstream = MagicMock()
    upstream.headers = httpx.Headers({"content-type": "text/event-stream"})
    upstream.status_code = 200

    async def aiter_bytes() -> object:
        for chunk in chunks:
            yield chunk

    upstream.aiter_bytes = aiter_bytes
    upstream.aclose = AsyncMock()

    handler = object.__new__(HeadroomProxy)
    handler._next_request_id = AsyncMock(return_value="rid-passthrough")
    handler._record_request_outcome = AsyncMock(return_value=None)
    max_buffer = 0
    parse_usage = StreamingMixin._parse_sse_usage_from_buffer.__get__(handler, HeadroomProxy)

    def recording_parse(state: dict, provider: str) -> dict | None:
        nonlocal max_buffer
        result = parse_usage(state, provider)
        max_buffer = max(max_buffer, len(state["sse_buffer"]))
        return result

    handler._parse_sse_usage_from_buffer = recording_parse

    response = await handler._handle_streaming_passthrough(
        _FakeRequest(),
        "https://api.openai.com/v1",
        "chat/completions",
        "openai",
        _upstream_response=upstream,
    )
    b"".join([chunk async for chunk in response.body_iterator])

    assert max_buffer <= _SCAN_OVERLAP
    outcome = handler._record_request_outcome.await_args.args[0]
    assert (outcome.provider_input_tokens, outcome.output_tokens) == (7, 3)


async def _no_usage_outcome(chunks: list[bytes]) -> object:
    proxy = _make_direct_proxy(chunks, finalize_mock=False)
    proxy._record_request_outcome = AsyncMock(return_value=None)
    await _consume_direct(proxy, prefix_tracker=_RecordingTracker())
    proxy._record_request_outcome.assert_awaited_once()
    return proxy._record_request_outcome.await_args.args[0]


def _data_frame(payload: dict) -> bytes:
    return b"data: " + json.dumps(payload, separators=(",", ":")).encode() + b"\n\n"


_STOP_FRAME = _data_frame({"type": "message_stop"})


@pytest.mark.asyncio
async def test_no_usage_estimate_counts_deltas_past_the_mirror_cap() -> None:
    delta = {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "abcd"}}
    wire = _data_frame(delta) * 150_000 + _STOP_FRAME
    assert len(wire) > 10 * 1024 * 1024
    chunks = [wire[i : i + 8192] for i in range(0, len(wire), 8192)]

    outcome = await _no_usage_outcome(chunks)

    assert outcome.output_tokens == 150_000
    assert outcome.tags["output_tokens_source"] == "estimated_text"


@pytest.mark.asyncio
async def test_no_usage_estimate_sees_the_output_ceiling_past_the_mirror_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import headroom.proxy.helpers as helpers

    monkeypatch.setattr(helpers, "MAX_SSE_BUFFER_SIZE", 256)
    ceiling = _data_frame({"type": "message_delta", "delta": {"stop_reason": "max_tokens"}})

    outcome = await _no_usage_outcome([_delta_event("abcd")] * 10 + [ceiling, _STOP_FRAME])

    # The request in _consume_direct asks for max_tokens=100.
    assert outcome.output_tokens == 100
    assert outcome.tags["output_tokens_source"] == "exact_ceiling"


@pytest.mark.asyncio
async def test_no_usage_estimate_falls_back_to_bytes_when_an_event_was_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import headroom.proxy.helpers as helpers

    monkeypatch.setattr(helpers, "MAX_SSE_BUFFER_SIZE", 256)
    chunks = [_delta_event("abcd"), _delta_event("x", pad=8000), _STOP_FRAME]

    outcome = await _no_usage_outcome(chunks)

    assert outcome.output_tokens == sum(map(len, chunks)) // 40
    assert outcome.tags["output_tokens_source"] == "estimated_bytes"


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", [["max_tokens"], {"reason": "max_tokens"}])
async def test_malformed_stop_reason_does_not_end_the_client_stream(reason: object) -> None:
    delta = {
        "type": "message_delta",
        "delta": {"stop_reason": reason},
        "usage": {"output_tokens": 7},
    }
    proxy = _make_direct_proxy([_data_frame(delta), _STOP_FRAME], finalize_mock=False)
    proxy._record_request_outcome = AsyncMock(return_value=None)

    raw = await _consume_direct(proxy, prefix_tracker=None)

    assert raw == _data_frame(delta) + _STOP_FRAME
    outcome = proxy._record_request_outcome.await_args.args[0]
    assert (outcome.output_tokens, outcome.status_code) == (7, 200)
