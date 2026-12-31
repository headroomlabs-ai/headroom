"""Unit 3: WebSocket session lifecycle + deterministic relay cancellation.

These tests exercise the Codex WS handler with a fake upstream and a
fake client WebSocket so we can drive the relay halves through their
real code paths (not mocked) and assert on registry / task state.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest

import headroom.proxy.handlers.openai as openai_module
from headroom.ccr_files import FileRetrieval
from headroom.proxy.handlers.openai import OpenAIHandlerMixin
from headroom.proxy.ws_session_registry import WebSocketSessionRegistry

# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class _TokenCounter:
    def count_text(self, text: str) -> int:
        return len(text.split())


class _DummyMetrics:
    def __init__(self) -> None:
        self.active_ws_sessions = 0
        self.active_ws_sessions_max = 0
        self.active_relay_tasks = 0
        self.ws_session_durations: list[float] = []
        self.stage_timings: list[tuple[str, dict[str, float]]] = []
        self.termination_causes: list[str] = []
        self.recorded_requests: list[dict] = []
        self.codex_ws_frames: list[dict] = []

    async def record_request(self, **kwargs):  # pragma: no cover
        self.recorded_requests.append(dict(kwargs))
        return None

    async def record_stage_timings(self, path: str, timings: dict[str, float]) -> None:
        self.stage_timings.append((path, dict(timings)))

    def inc_active_ws_sessions(self) -> None:
        self.active_ws_sessions += 1
        self.active_ws_sessions_max = max(self.active_ws_sessions_max, self.active_ws_sessions)

    def dec_active_ws_sessions(self) -> None:
        self.active_ws_sessions = max(0, self.active_ws_sessions - 1)

    def inc_active_relay_tasks(self, n: int = 1) -> None:
        self.active_relay_tasks += n

    def dec_active_relay_tasks(self, n: int = 1) -> None:
        self.active_relay_tasks = max(0, self.active_relay_tasks - n)

    def record_ws_session_duration(self, duration_ms: float, cause: str) -> None:
        self.ws_session_durations.append(duration_ms)
        self.termination_causes.append(cause)

    def record_codex_ws_frame(self, **kwargs) -> None:
        self.codex_ws_frames.append(dict(kwargs))


class _MemoryWsHandler:
    def __init__(self) -> None:
        self.config = SimpleNamespace(
            inject_context=False,
            inject_tools=True,
            project_root_override=str(Path(__file__).resolve().parent),
        )
        self._backend = False

    def compute_memory_tool_definitions(self, provider: str) -> list[dict]:
        assert provider == "openai"
        return [
            {
                "type": "function",
                "function": {
                    "name": "memory_search",
                    "description": "Search memory.",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]

    async def _ensure_initialized(self) -> None:
        self._backend = True

    def is_project_unresolved(self, request_context) -> bool:
        return False

    async def _execute_memory_tool(
        self,
        name: str,
        args: dict,
        user_id: str,
        provider: str,
        *,
        request_context=None,
    ) -> str:
        await self._ensure_initialized()
        if not self._backend:
            return '{"error": "backend not ready"}'
        assert (name, args, user_id, provider) == (
            "memory_search",
            {},
            user_id,
            "openai",
        )
        return '{"memories": []}'


class _DummyOpenAIHandler(OpenAIHandlerMixin):
    OPENAI_API_URL = "https://api.openai.com"

    def __init__(self, ws_sessions: WebSocketSessionRegistry | None = None) -> None:
        self.rate_limiter = None
        self.metrics = _DummyMetrics()
        self.config = SimpleNamespace(
            optimize=False,
            mode="token",
            retry_max_attempts=1,
            retry_base_delay_ms=1,
            retry_max_delay_ms=1,
            connect_timeout_seconds=10,
            openai_extra_headers=None,
        )
        self.usage_reporter = None
        self.openai_provider = SimpleNamespace(
            get_context_limit=lambda model: 128_000,
            get_token_counter=lambda model: _TokenCounter(),
        )
        self.openai_pipeline = SimpleNamespace(apply=MagicMock())
        self.anthropic_backend = None
        self.cost_tracker = None
        self.memory_handler = None
        self.ws_sessions = ws_sessions or WebSocketSessionRegistry()
        self.compression_executor_calls = 0
        self.compression_executor_timeouts: list[float] = []

    async def _next_request_id(self) -> str:
        return "req-lifecycle-test"

    async def _run_compression_in_executor(self, fn, *, timeout: float):
        self.compression_executor_calls += 1
        self.compression_executor_timeouts.append(timeout)
        return fn()

    async def _record_request_outcome(self, outcome) -> None:
        # Mirror of ``HeadroomProxy._record_request_outcome`` for the
        # mixin tests. Delegates to the free funnel function so the
        # wire shape is identical to production.
        from headroom.proxy.outcome import emit_request_outcome

        await emit_request_outcome(self, outcome)


class _CapturingLogger:
    def __init__(self) -> None:
        self.entries = []

    def log(self, entry) -> None:  # noqa: ANN001
        self.entries.append(entry)


class _FakeWebSocketDisconnect(Exception):
    """Mirrors the ``WebSocketDisconnect`` type-name check in the handler.

    The production code identifies "normal client gone" by
    ``"WebSocketDisconnect" in type(e).__name__`` — so the fake exception
    type name must start with ``WebSocketDisconnect``.
    """

    code = 1001


# Force the type-name substring match in the handler.
_FakeWebSocketDisconnect.__name__ = "WebSocketDisconnect_Fake"


class _FakeUpstreamClose(Exception):
    def __init__(self, code: int, reason: str) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason


class _FakeWebSocket:
    """Scripted client WebSocket that can delay / disconnect mid-stream."""

    def __init__(
        self,
        frames: list[str] | None = None,
        *,
        headers: dict[str, str] | None = None,
        disconnect_after_n_sends: int | None = None,
        hold_after_initial: bool = False,
        call_log: list[str] | None = None,
    ) -> None:
        self.headers = dict(
            headers
            or {
                "authorization": "Bearer test",
                "user-agent": "codex-cli/0.5",
            }
        )
        self._frames = list(frames or [])
        self._hold_after_initial = hold_after_initial
        self._disconnect_after_n_sends = disconnect_after_n_sends
        self.sent_text: list[str] = []
        self.sent_bytes: list[bytes] = []
        self.accepted_subprotocol: str | None = None
        self.accepted_headers: list[tuple[bytes, bytes]] | None = None
        self.accepted_event = asyncio.Event()
        self.closed = False
        self.close_code: int | None = None
        self.close_reason: str | None = None
        self._call_log = call_log
        # "client" can trip this event to simulate mid-stream disconnect.
        self._disconnect_event = asyncio.Event()
        self.client = SimpleNamespace(host="127.0.0.1", port=12345)

    async def accept(self, subprotocol=None, headers=None) -> None:
        self.accepted_subprotocol = subprotocol
        self.accepted_headers = list(headers) if headers is not None else None
        self.accepted_event.set()
        if self._call_log is not None:
            self._call_log.append("accept")

    async def receive_text(self) -> str:
        if self._frames:
            return self._frames.pop(0)
        if self._hold_after_initial:
            # Wait for simulated client disconnect.
            await self._disconnect_event.wait()
        # Use an exception type whose name starts with ``WebSocketDisconnect``
        # so the handler's ``type(e).__name__`` check classifies this as a
        # normal client exit (not a ``client_error``).
        raise _FakeWebSocketDisconnect("client closed")

    async def send_text(self, text: str) -> None:
        self.sent_text.append(text)
        if (
            self._disconnect_after_n_sends is not None
            and len(self.sent_text) >= self._disconnect_after_n_sends
        ):
            # Trigger the "client gone" signal the next receive_text will see.
            self._disconnect_event.set()

    async def send_bytes(self, data: bytes) -> None:
        self.sent_bytes.append(data)

    async def close(self, code: int | None = None, reason: str | None = None) -> None:
        self.closed = True
        if code is not None or self.close_code is None:
            self.close_code = code
        if reason is not None or self.close_reason is None:
            self.close_reason = reason

    def trigger_disconnect(self) -> None:
        self._disconnect_event.set()


class _FakeHeaders:
    """Minimal stand-in for websockets' handshake ``Headers``.

    Exposes both ``raw_items()`` (preferred by the production header
    extractor to survive duplicate names like ``set-cookie``) and
    ``items()``.
    """

    def __init__(self, pairs) -> None:
        if isinstance(pairs, dict):
            pairs = list(pairs.items())
        self._pairs = [(str(k), str(v)) for k, v in pairs]

    def raw_items(self):
        return list(self._pairs)

    def items(self):
        return list(self._pairs)


class _FakeUpstream:
    """Upstream that streams scripted events then optionally blocks.

    ``hold_after_events`` makes the async iterator wait forever after the
    scripted events are exhausted — that mirrors a real upstream that
    keeps the connection open after a ``response.completed`` event. The
    handler's ``_upstream_to_client`` will block on it, so the only way
    the outer ``asyncio.wait`` can progress is via the client-side task
    completing — which is exactly the cancel-partner path we want to
    test.
    """

    def __init__(
        self,
        events: list[str],
        *,
        hold_after_events: bool = False,
        raise_mid_stream: Exception | None = None,
        response_headers=None,
        close_code: int | None = None,
    ) -> None:
        self._events = list(events)
        self._hold_after_events = hold_after_events
        self._raise_mid_stream = raise_mid_stream
        self.close_code = close_code
        self.sent: list[str] = []
        self.closed = False
        # Mirror websockets' ClientConnection.response.headers, which is the
        # only place OpenAI delivers the Codex x-codex-* subscription window.
        self.response = SimpleNamespace(headers=_FakeHeaders(response_headers or []))

    async def __aenter__(self) -> _FakeUpstream:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        self.closed = True

    async def send(self, payload: str) -> None:
        self.sent.append(payload)

    async def close(self) -> None:
        self.closed = True

    def __aiter__(self):
        return self._iter()

    async def _iter(self):
        for ev in self._events:
            yield ev
        if self._raise_mid_stream is not None:
            raise self._raise_mid_stream
        if self._hold_after_events:
            # Wait forever — until the task is cancelled by the handler.
            await asyncio.Event().wait()


def _delta_compression_handler():
    from types import MethodType

    from headroom.transforms.content_router import (
        CompressionStrategy,
        ContentRouter,
        RouterCompressionResult,
    )

    router = ContentRouter()

    def compress(self, content, **kwargs):
        return RouterCompressionResult(
            original=content,
            compressed="ordinary output compressed",
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _DummyOpenAIHandler()
    handler.config.optimize = True
    handler.openai_pipeline = SimpleNamespace(transforms=[router])
    return handler


async def _relay_delta_outputs(handler, calls, call_ids):
    """Compact Codex wire fixture: the continuation omits its producing calls."""
    output = " ".join(f"synthetic_original_{i}" for i in range(300))
    deltas = [
        {
            "type": "response.create",
            "response": {
                "model": "gpt-5.4",
                "previous_response_id": "resp_tools",
                "input": [
                    {"type": "custom_tool_call_output", "call_id": call_id, "output": output}
                ],
            },
        }
        for call_id in call_ids
    ]
    completed = asyncio.Event()

    class DeltaClient(_FakeWebSocket):
        first = True

        async def receive_text(self):
            if not self.first:
                await completed.wait()
            self.first = False
            return await super().receive_text()

        async def send_text(self, text):
            await super().send_text(text)
            if json.loads(text).get("type") == "response.completed":
                completed.set()

    client = DeltaClient(frames=[_first_frame(), *(json.dumps(frame) for frame in deltas)])
    upstream = _FakeUpstream(
        [
            json.dumps({"type": "response.created", "response": {"id": "resp_tools"}}),
            *(json.dumps({"type": "response.output_item.done", "item": call}) for call in calls),
            json.dumps({"type": "response.completed", "response": {"id": "resp_tools"}}),
        ],
        hold_after_events=True,
    )
    with patch.dict(sys.modules, {"websockets": _make_fake_websockets_module(upstream)}):
        await asyncio.wait_for(handler.handle_openai_responses_ws(client), timeout=2.0)
    forwarded = [json.loads(frame)["response"] for frame in upstream.sent[1:]]
    return output, deltas, forwarded


def _retrieval_call(call_id):
    return {
        "type": "custom_tool_call",
        "call_id": call_id,
        "name": "exec",
        "input": 'const r = await tools.mcp__headroom__headroom_retrieve({hash: "fixture"});text(r);',
    }


@pytest.mark.asyncio
async def test_ws_delta_retrieval_outputs_and_retries_stay_verbatim():
    handler = _delta_compression_handler()
    original, deltas, forwarded = await _relay_delta_outputs(
        handler, [_retrieval_call("call_delta")], ["call_delta", "call_delta"]
    )

    assert len(forwarded) == 2
    assert forwarded == [frame["response"] for frame in deltas]
    assert all(frame["input"][0]["output"] == original for frame in forwarded)


@pytest.mark.asyncio
async def test_ws_delta_fetched_original_stays_verbatim(tmp_path):
    handler = _delta_compression_handler()
    handler.file_retrieval = FileRetrieval(tmp_path, tmp_path)
    call = {
        "type": "local_shell_call",
        "call_id": "call_cat",
        "action": {"command": ["cat", str(tmp_path / f"{'a' * 64}.txt")]},
    }

    original, _deltas, forwarded = await _relay_delta_outputs(handler, [call], ["call_cat"])

    assert forwarded[0]["input"][0]["output"] == original


@pytest.mark.asyncio
async def test_ws_delta_retrieval_old_compressor_signature_fails_open():
    handler = _delta_compression_handler()
    calls = 0

    def old_compress(
        payload,
        *,
        model,
        request_id,
        timing=None,
        client=None,
        savings_tags=None,
        deadline_started_at=None,
    ):
        nonlocal calls
        calls += 1
        return {"model": model, "input": "legacy compressed"}, True, 5, ["text"], None, 10, 5, 10

    handler._compress_openai_responses_payload = old_compress
    original, deltas, forwarded = await _relay_delta_outputs(
        handler, [_retrieval_call("call_old")], ["call_old", "call_old"]
    )

    assert calls == 1  # Only the first frame, before any retrieval identity exists.
    assert forwarded == [frame["response"] for frame in deltas]
    assert all(frame["input"][0]["output"] == original for frame in forwarded)


@pytest.mark.asyncio
async def test_ws_delta_retrieval_context_does_not_cross_connections():
    handler = _delta_compression_handler()
    await _relay_delta_outputs(handler, [_retrieval_call("reused_id")], ["reused_id"])
    ordinary = {
        "type": "custom_tool_call",
        "call_id": "ordinary_id",
        "name": "exec",
        "input": 'const r = await tools.exec_command({cmd: "echo synthetic"});text(r);',
    }
    original, _deltas, forwarded = await _relay_delta_outputs(
        handler, [ordinary], ["ordinary_id", "reused_id"]
    )

    assert len(forwarded) == 2
    assert all(frame["input"][0]["output"] != original for frame in forwarded)


@pytest.mark.asyncio
async def test_ws_delta_tool_context_limit_preserves_untracked_outputs(monkeypatch, caplog):
    monkeypatch.setattr(openai_module, "_OPENAI_RESPONSES_TOOL_CONTEXT_LIMIT", 1, raising=False)
    handler = _delta_compression_handler()
    original, deltas, forwarded = await _relay_delta_outputs(
        handler,
        [_retrieval_call("call_first"), _retrieval_call("call_overflow")],
        ["call_first", "call_overflow"],
    )

    assert len(forwarded) == 2
    assert forwarded == [frame["response"] for frame in deltas]
    assert all(frame["input"][0]["output"] == original for frame in forwarded)
    assert "WS retrieval context limit reached" in caplog.text


def _make_fake_websockets_module(
    upstream: _FakeUpstream | None,
    *,
    call_log: list[str] | None = None,
    connect_calls: list[tuple[tuple, dict]] | None = None,
    connect_classes: list[type] | None = None,
    connect_error: Exception | None = None,
    connect_error_by_host: dict[str, Exception] | None = None,
    stall_hosts: set[str] | None = None,
    success_latency_by_host: dict[str, float] | None = None,
    cancelled_hosts: list[str] | None = None,
    fake_clock=None,
):
    """Build a fake ``websockets`` module.

    Production does ``upstream = await websockets.connect(...)``, so
    ``connect`` is an awaitable class mirroring websockets' connect class
    (including ``process_redirect``).
    """
    module = MagicMock()

    class _FakeConnect:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        def __await__(self):
            async def _resolve():
                if call_log is not None:
                    call_log.append("connect")
                if connect_classes is not None:
                    connect_classes.append(type(self))
                if connect_calls is not None:
                    connect_calls.append((self.args, dict(self.kwargs)))
                host = self.kwargs.get("host")
                if stall_hosts is not None and host in stall_hosts:
                    try:
                        await asyncio.Event().wait()
                    except asyncio.CancelledError:
                        if cancelled_hosts is not None:
                            cancelled_hosts.append(host)
                        raise
                if connect_error_by_host is not None and host in connect_error_by_host:
                    error = connect_error_by_host[host]
                    if fake_clock is not None and isinstance(error, TimeoutError):
                        fake_clock.advance(float(self.kwargs.get("open_timeout", 0) or 0))
                    raise error
                if connect_error is not None:
                    raise connect_error
                if success_latency_by_host is not None and fake_clock is not None:
                    fake_clock.advance(success_latency_by_host.get(host, 0.0))
                return upstream

            return _resolve().__await__()

        def process_redirect(self, exc):
            return "redirect-followed"

    module.connect = _FakeConnect
    module.Subprotocol = str
    return module


def _first_frame() -> str:
    return json.dumps(
        {
            "type": "response.create",
            "response": {"model": "gpt-5.4", "input": "hi"},
        }
    )


def _codex_lite_headers(*, chatgpt: bool) -> dict[str, str]:
    headers = {
        "authorization": "Bearer test",
        "X-OpenAI-Internal-Codex-Responses-Lite": "true",
        "X-OpenAI-Debug": "keep-me",
    }
    if chatgpt:
        headers["ChatGPT-Account-ID"] = "acct-123"
    return headers


@pytest.mark.asyncio
async def test_ws_first_frame_output_shaper_rewrites_without_compression(monkeypatch):
    monkeypatch.setenv("HEADROOM_OUTPUT_SHAPER", "1")
    monkeypatch.setenv("HEADROOM_VERBOSITY_LEVEL", "2")
    monkeypatch.delenv("HEADROOM_OUTPUT_HOLDOUT", raising=False)
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps(
            {
                "type": "response.completed",
                "response": {
                    "id": "r_1",
                    "usage": {"input_tokens": 10, "output_tokens": 1},
                },
            }
        ),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)
    client_ws = _FakeWebSocket(frames=[_first_frame()])
    handler = _DummyOpenAIHandler()
    handler.config.optimize = False
    outcomes = []

    async def _record_request_outcome(outcome):
        outcomes.append(outcome)

    handler._record_request_outcome = _record_request_outcome

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    sent = json.loads(upstream.sent[0])
    payload = sent["response"]
    assert "<headroom_output_shaping>" in payload["instructions"]
    # text.verbosity is no longer injected: steering is the only lever.
    assert "text" not in payload
    assert any(t == "output_shaper:verbosity:L2" for t in outcomes[-1].transforms_applied)


@pytest.mark.asyncio
async def test_ws_output_shaper_stratum_uses_frame_input_tokens(monkeypatch):
    monkeypatch.setenv("HEADROOM_OUTPUT_SHAPER", "1")
    monkeypatch.setenv("HEADROOM_VERBOSITY_LEVEL", "2")
    long_input = " ".join(f"word{i}" for i in range(2500))
    first_frame = json.dumps(
        {
            "type": "response.create",
            "response": {"model": "gpt-5.4", "input": long_input},
        }
    )
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps(
            {
                "type": "response.completed",
                "response": {
                    "id": "r_1",
                    "usage": {"input_tokens": 3000, "output_tokens": 1},
                },
            }
        ),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)
    client_ws = _FakeWebSocket(frames=[first_frame])
    handler = _DummyOpenAIHandler()
    outcomes = []

    async def _record_request_outcome(outcome):
        outcomes.append(outcome)

    handler._record_request_outcome = _record_request_outcome

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    transforms = outcomes[-1].transforms_applied
    assert any(t.startswith("output_shaper:stratum:gpt|new_user_ask|s|") for t in transforms)
    assert not any(t.startswith("output_shaper:stratum:gpt|new_user_ask|xs|") for t in transforms)


@pytest.mark.asyncio
async def test_ws_output_shaper_respects_bypass(monkeypatch):
    monkeypatch.setenv("HEADROOM_OUTPUT_SHAPER", "1")
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)
    first = _first_frame()
    client_ws = _FakeWebSocket(frames=[first])
    client_ws.headers = {
        "authorization": "Bearer test",
        "x-headroom-bypass": "true",
    }
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert upstream.sent[0] == first


@pytest.mark.asyncio
async def test_ws_output_shaper_holdout_labels_without_rewrite(monkeypatch):
    monkeypatch.setenv("HEADROOM_OUTPUT_SHAPER", "1")
    monkeypatch.setenv("HEADROOM_OUTPUT_HOLDOUT", "1")
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps(
            {
                "type": "response.completed",
                "response": {
                    "id": "r_1",
                    "usage": {"input_tokens": 10, "output_tokens": 1},
                },
            }
        ),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)
    first = _first_frame()
    client_ws = _FakeWebSocket(frames=[first])
    handler = _DummyOpenAIHandler()
    outcomes = []

    async def _record_request_outcome(outcome):
        outcomes.append(outcome)

    handler._record_request_outcome = _record_request_outcome

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert upstream.sent[0] == first
    transforms = outcomes[-1].transforms_applied
    assert any(t.startswith("output_shaper:control:") for t in transforms)
    assert not any(t == "output_shaper:verbosity:L2" for t in transforms)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ws_first_frame_compression_uses_bounded_executor(monkeypatch):
    """Codex WS compression must not run synchronously on the event loop."""
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)

    client_ws = _FakeWebSocket(frames=[_first_frame()])
    handler = _DummyOpenAIHandler()
    handler.config.optimize = True
    monkeypatch.setattr(openai_module, "COMPRESSION_TIMEOUT_SECONDS", 30.0)
    expected_timeout = getattr(
        openai_module,
        "_CODEX_WS_COMPRESSION_TIMEOUT_SECONDS",
        5.0,
    )
    handler._compress_openai_responses_payload = MagicMock(
        return_value=(
            {"model": "gpt-5.4", "input": "hi"},
            False,
            0,
            [],
            "router_no_compression",
            10,
            10,
        )
    )

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert handler.compression_executor_calls == 1
    assert handler.compression_executor_timeouts == [expected_timeout]
    handler._compress_openai_responses_payload.assert_called_once()


@pytest.mark.asyncio
async def test_ws_first_frame_timeout_uses_timeout_reason(caplog, monkeypatch):
    """Codex WS compression timeout must stay bounded and visible."""
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)

    client_ws = _FakeWebSocket(frames=[_first_frame()])
    handler = _DummyOpenAIHandler()
    handler.config.optimize = True
    monkeypatch.setattr(openai_module, "COMPRESSION_TIMEOUT_SECONDS", 30.0)
    monkeypatch.setattr(
        openai_module,
        "_CODEX_WS_COMPRESSION_TIMEOUT_SECONDS",
        0.01,
        raising=False,
    )

    async def _timeout_run(fn, *, timeout: float):
        handler.compression_executor_calls += 1
        handler.compression_executor_timeouts.append(timeout)
        raise asyncio.TimeoutError("simulated timeout")

    handler._run_compression_in_executor = _timeout_run  # type: ignore[method-assign]
    caplog.set_level(logging.INFO, logger="headroom.proxy")

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert handler.compression_executor_timeouts == [0.01]
    assert "reason=compression_timeout" in caplog.text


@pytest.mark.asyncio
async def test_ws_first_frame_non_timeout_exception_keeps_generic_reason(
    caplog,
    monkeypatch,
):
    """Codex WS non-timeout compression failures still log the generic reason."""
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)

    client_ws = _FakeWebSocket(frames=[_first_frame()])
    handler = _DummyOpenAIHandler()
    handler.config.optimize = True
    monkeypatch.setattr(openai_module, "COMPRESSION_TIMEOUT_SECONDS", 30.0)
    monkeypatch.setattr(
        openai_module,
        "_CODEX_WS_COMPRESSION_TIMEOUT_SECONDS",
        0.01,
        raising=False,
    )

    async def _error_run(fn, *, timeout: float):
        handler.compression_executor_calls += 1
        handler.compression_executor_timeouts.append(timeout)
        raise RuntimeError("simulated failure")

    handler._run_compression_in_executor = _error_run  # type: ignore[method-assign]
    caplog.set_level(logging.INFO, logger="headroom.proxy")

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert handler.compression_executor_timeouts == [0.01]
    assert "reason=compression_exception" in caplog.text


@pytest.mark.asyncio
async def test_ws_later_frame_compression_is_actually_forwarded(monkeypatch):
    """Regression for issue #2819: a later (2nd+) Codex WS response.create
    frame whose compressor reports ``modified=True`` must have the REWRITTEN
    payload sent upstream — not the original raw frame.

    A misplaced ``return`` (introduced in #1579) sat at the same indentation
    as the surrounding ``except`` block, so it fired unconditionally after
    every later-frame compression attempt — success or failure — and always
    forwarded ``raw_after_store`` (the pre-compression frame). Compressed
    later frames were silently discarded on the wire, and the token/savings
    accounting that only runs on the (dead) success path never accumulated,
    which is why ``headroom perf`` showed 0 tokens for Codex sessions with
    multiple turns.
    """
    second_frame = _first_frame()
    upstream = _FakeUpstream([], hold_after_events=True)
    fake_ws_mod = _make_fake_websockets_module(upstream)

    client_ws = _FakeWebSocket(
        frames=[_first_frame(), second_frame],
        hold_after_initial=True,
        disconnect_after_n_sends=None,
    )
    handler = _DummyOpenAIHandler()
    handler.config.optimize = True
    monkeypatch.setattr(openai_module, "COMPRESSION_TIMEOUT_SECONDS", 30.0)

    compressed_inner = {"model": "gpt-5.4", "input": "compressed"}
    calls = 0

    def _compress(payload, *, model, request_id, timing=None, client=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            # First frame: not modified (exercises the other call site).
            return payload, False, 0, [], "router_no_compression", 10, 10, 0
        # Later frame: compressor DID find savings.
        return compressed_inner, True, 5, ["text"], "compressed", 10, 5, 10

    async def _trigger() -> None:
        await asyncio.sleep(0.05)
        client_ws.trigger_disconnect()

    handler._compress_openai_responses_payload = _compress  # type: ignore[method-assign]

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        trigger_task = asyncio.create_task(_trigger())
        try:
            await asyncio.wait_for(handler.handle_openai_responses_ws(client_ws), timeout=2.0)
        finally:
            trigger_task.cancel()
            try:
                await trigger_task
            except asyncio.CancelledError:
                pass

    # The compressed payload must reach upstream for the later frame — not
    # the untouched original second_frame.
    assert upstream.sent[-1] != second_frame
    assert json.loads(upstream.sent[-1])["response"] == compressed_inner

    # The success-path bookkeeping (tokens_saved / frame count) must run —
    # proof the "modified" branch executed rather than short-circuiting.
    modified_frames = [frame for frame in handler.metrics.codex_ws_frames if frame.get("modified")]
    assert modified_frames, "expected at least one frame recorded as modified=True"


@pytest.mark.asyncio
async def test_ws_later_frame_non_timeout_exception_falls_back_to_original(caplog, monkeypatch):
    """A non-timeout compression exception on a later frame must forward the
    original frame via the except-block return (the line this PR moved back
    inside the except), not fall through to the (now correctly gated)
    success-path handling below it.
    """
    second_frame = _first_frame()
    upstream = _FakeUpstream([], hold_after_events=True)
    fake_ws_mod = _make_fake_websockets_module(upstream)

    client_ws = _FakeWebSocket(
        frames=[_first_frame(), second_frame],
        hold_after_initial=True,
    )
    handler = _DummyOpenAIHandler()
    handler.config.optimize = True
    monkeypatch.setattr(openai_module, "COMPRESSION_TIMEOUT_SECONDS", 30.0)

    calls = 0

    async def _run(fn, *, timeout: float):
        nonlocal calls
        calls += 1
        handler.compression_executor_calls += 1
        handler.compression_executor_timeouts.append(timeout)
        if calls == 2:
            raise RuntimeError("simulated later-frame compression failure")
        return fn()

    def _noop_compress(payload, *, model, request_id, timing=None, client=None):
        return payload, False, 0, [], "test_noop", 10, 10, 0

    async def _trigger() -> None:
        await asyncio.sleep(0.05)
        client_ws.trigger_disconnect()

    handler._compress_openai_responses_payload = _noop_compress  # type: ignore[method-assign]
    handler._run_compression_in_executor = _run  # type: ignore[method-assign]
    caplog.set_level(logging.INFO, logger="headroom.proxy")

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        trigger_task = asyncio.create_task(_trigger())
        try:
            await asyncio.wait_for(handler.handle_openai_responses_ws(client_ws), timeout=2.0)
        finally:
            trigger_task.cancel()
            try:
                await trigger_task
            except asyncio.CancelledError:
                pass

    # The failed later frame must forward the original, unmodified frame.
    assert upstream.sent[-1] == second_frame
    assert "reason=compression_exception" in caplog.text


@pytest.mark.asyncio
async def test_ws_later_frame_timeout_records_failed_frame(caplog, monkeypatch):
    """Later Codex WS compression timeout records failed frame metrics."""
    second_frame = _first_frame()
    upstream = _FakeUpstream([], hold_after_events=True)
    fake_ws_mod = _make_fake_websockets_module(upstream)

    client_ws = _FakeWebSocket(
        frames=[_first_frame(), second_frame],
        hold_after_initial=True,
    )
    handler = _DummyOpenAIHandler()
    handler.config.optimize = True
    monkeypatch.setattr(openai_module, "COMPRESSION_TIMEOUT_SECONDS", 30.0)
    monkeypatch.setattr(
        openai_module,
        "_CODEX_WS_COMPRESSION_TIMEOUT_SECONDS",
        0.01,
        raising=False,
    )

    def _noop_compress(payload, *, model, request_id, timing=None):
        return payload, False, 0, [], "test_noop", 10, 10, 0

    calls = 0

    async def _run(fn, *, timeout: float):
        nonlocal calls
        calls += 1
        handler.compression_executor_calls += 1
        handler.compression_executor_timeouts.append(timeout)
        if calls == 2:
            raise asyncio.TimeoutError("simulated later-frame timeout")
        return fn()

    async def _trigger() -> None:
        await asyncio.sleep(0.05)
        client_ws.trigger_disconnect()

    handler._compress_openai_responses_payload = _noop_compress  # type: ignore[method-assign]
    handler._run_compression_in_executor = _run  # type: ignore[method-assign]
    caplog.set_level(logging.INFO, logger="headroom.proxy")

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        trigger_task = asyncio.create_task(_trigger())
        try:
            await asyncio.wait_for(handler.handle_openai_responses_ws(client_ws), timeout=2.0)
        finally:
            trigger_task.cancel()
            try:
                await trigger_task
            except asyncio.CancelledError:
                pass

    failed_frames = [frame for frame in handler.metrics.codex_ws_frames if frame.get("failed")]
    assert handler.compression_executor_timeouts == [0.01, 0.01]
    assert upstream.sent[-1] == second_frame
    assert failed_frames and failed_frames[-1]["elapsed_ms"] > 0
    assert "reason=compression_timeout" in caplog.text


@pytest.mark.asyncio
async def test_happy_path_registry_empty_after_response_completed():
    """Normal session completes — both relay tasks done, registry empty."""
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)

    client_ws = _FakeWebSocket(frames=[_first_frame()])
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert handler.ws_sessions.active_count() == 0
    assert handler.metrics.active_ws_sessions == 0
    # termination_cause captured
    assert handler.metrics.termination_causes
    # Either "response_completed" or "client_disconnect" — both are
    # acceptable here depending on which relay half exited first; the
    # important thing is we recorded one.
    assert handler.metrics.termination_causes[-1] in {
        "response_completed",
        "client_disconnect",
        "upstream_disconnect",
    }


@pytest.mark.asyncio
async def test_ws_session_metrics_include_response_completed_usage():
    """Codex WS sessions should report real upstream usage, not zero-token sessions."""

    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps(
            {
                "type": "response.completed",
                "response": {
                    "id": "r_1",
                    "usage": {
                        "input_tokens": 100,
                        "input_tokens_details": {"cached_tokens": 75},
                        "output_tokens": 12,
                    },
                },
            }
        ),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)

    client_ws = _FakeWebSocket(frames=[_first_frame()])
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert handler.metrics.recorded_requests
    recorded = handler.metrics.recorded_requests[-1]
    assert recorded["input_tokens"] == 100
    assert recorded["output_tokens"] == 12
    assert recorded["cache_read_tokens"] == 75
    assert recorded["cache_write_tokens"] == 25
    assert recorded["uncached_input_tokens"] == 25
    # The write above is the uncached slice, not a billed write: flagged, or
    # pricing bills those 25 tokens twice.
    assert recorded["cache_inferred"] is True


@pytest.mark.asyncio
async def test_ws_session_metrics_use_reported_cache_writes():
    """Responses now reports billed cache writes; they are the truth, not the
    uncached remainder, and pricing must treat them as real writes."""

    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps(
            {
                "type": "response.completed",
                "response": {
                    "id": "r_1",
                    "usage": {
                        "input_tokens": 100,
                        "input_tokens_details": {"cached_tokens": 75, "cache_write_tokens": 20},
                        "output_tokens": 12,
                    },
                },
            }
        ),
    ]
    fake_ws_mod = _make_fake_websockets_module(_FakeUpstream(upstream_events))
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(_FakeWebSocket(frames=[_first_frame()]))

    recorded = handler.metrics.recorded_requests[-1]
    assert recorded["cache_read_tokens"] == 75
    assert recorded["cache_write_tokens"] == 20
    assert recorded["uncached_input_tokens"] == 5
    assert recorded["cache_inferred"] is False


@pytest.mark.asyncio
async def test_ws_session_metrics_include_dashboard_performance_timings():
    """Codex WS response metrics should feed the dashboard Performance tab."""

    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps(
            {
                "type": "response.completed",
                "response": {
                    "id": "r_1",
                    "usage": {
                        "input_tokens": 100,
                        "input_tokens_details": {"cached_tokens": 75},
                        "output_tokens": 12,
                    },
                },
            }
        ),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)

    client_ws = _FakeWebSocket(frames=[_first_frame()])
    handler = _DummyOpenAIHandler()
    handler.config.optimize = True

    def _noop_compress(payload, *, model, request_id, timing=None):
        if timing is not None:
            timing["compression_live_unit_extraction"] = 2.0
            timing["compression_unit_router_strategy_passthrough"] = 3.0
        return payload, False, 0, [], "test_noop", 10, 10, 0

    handler._compress_openai_responses_payload = _noop_compress  # type: ignore[method-assign]

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert handler.metrics.recorded_requests
    recorded = handler.metrics.recorded_requests[-1]
    assert recorded["overhead_ms"] > 0
    assert recorded["ttfb_ms"] > 0
    assert recorded["pipeline_timing"]["codex_ws.compression"] > 0
    assert recorded["pipeline_timing"]["codex_ws.upstream_first_event"] > 0
    assert recorded["pipeline_timing"]["codex_ws.compression_preflight_serialization"] > 0
    assert recorded["pipeline_timing"]["codex_ws.compression_executor_wait_run"] > 0
    assert recorded["pipeline_timing"]["codex_ws.compression_live_unit_extraction"] == 2.0
    assert (
        recorded["pipeline_timing"]["codex_ws.compression_unit_router_strategy_passthrough"] == 3.0
    )


@pytest.mark.asyncio
async def test_ws_multi_turn_request_ids_are_unique():
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps(
            {
                "type": "response.completed",
                "response": {
                    "id": "r_1",
                    "usage": {
                        "input_tokens": 100,
                        "input_tokens_details": {"cached_tokens": 75},
                        "output_tokens": 12,
                    },
                },
            }
        ),
        json.dumps({"type": "response.created", "response": {"id": "r_2"}}),
        json.dumps(
            {
                "type": "response.completed",
                "response": {
                    "id": "r_2",
                    "usage": {
                        "input_tokens": 160,
                        "input_tokens_details": {"cached_tokens": 120},
                        "output_tokens": 20,
                    },
                },
            }
        ),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)

    client_ws = _FakeWebSocket(frames=[_first_frame()])
    handler = _DummyOpenAIHandler()
    handler.logger = _CapturingLogger()

    counter = 0

    async def _next_request_id() -> str:
        nonlocal counter
        counter += 1
        return f"req-ws-{counter}"

    handler._next_request_id = _next_request_id  # type: ignore[method-assign]

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    logged = handler.logger.entries
    assert len(logged) == 2
    request_ids = [entry.request_id for entry in logged]
    assert len(set(request_ids)) == len(request_ids)
    assert [entry.input_tokens_optimized for entry in logged] == [100, 160]
    assert [entry.output_tokens for entry in logged] == [12, 20]


@pytest.mark.asyncio
async def test_ws_no_delta_turn_emits_no_extra_request_log():
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)

    client_ws = _FakeWebSocket(frames=[_first_frame()])
    handler = _DummyOpenAIHandler()
    handler.logger = _CapturingLogger()

    counter = 0

    async def _next_request_id() -> str:
        nonlocal counter
        counter += 1
        return f"req-ws-{counter}"

    handler._next_request_id = _next_request_id  # type: ignore[method-assign]

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert len(handler.logger.entries) == 1
    assert all(entry.input_tokens_optimized == 0 for entry in handler.logger.entries)
    assert all(entry.output_tokens == 0 for entry in handler.logger.entries)


@pytest.mark.asyncio
async def test_ws_session_log_prefix_uses_session_id(caplog: pytest.LogCaptureFixture):
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps(
            {
                "type": "response.completed",
                "response": {
                    "id": "r_1",
                    "usage": {
                        "input_tokens": 100,
                        "input_tokens_details": {"cached_tokens": 75},
                        "output_tokens": 12,
                    },
                },
            }
        ),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)

    client_ws = _FakeWebSocket(frames=[_first_frame()])
    handler = _DummyOpenAIHandler()
    handler.logger = _CapturingLogger()

    counter = 0

    async def _next_request_id() -> str:
        nonlocal counter
        counter += 1
        return f"req-ws-{counter}"

    handler._next_request_id = _next_request_id  # type: ignore[method-assign]
    caplog.set_level(logging.INFO, logger="headroom.proxy")

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert handler.logger.entries
    turn_request_id = handler.logger.entries[0].request_id
    assert turn_request_id != "req-ws-1"
    # Session lifecycle and PERF lines keep the session id so a session's log
    # lines stay greppable together. The dashboard feed row retains its fresh
    # per-turn id independently.
    assert "[req-ws-1] WS /v1/responses accepted" in caplog.text
    assert "[req-ws-1] WS /v1/responses completed" in caplog.text
    assert "[req-ws-1] PERF" in caplog.text
    assert f"[{turn_request_id}] PERF" not in caplog.text


@pytest.mark.asyncio
async def test_ws_opt_in_flattens_response_create_for_openai_compatible_upstream(monkeypatch):
    """Some OpenAI-compatible WS gateways expect top-level response.create payloads."""

    monkeypatch.setenv("HEADROOM_OPENAI_WS_FLATTEN_RESPONSE_CREATE", "1")
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)

    first = json.dumps(
        {
            "type": "response.create",
            "event_id": "evt_flatten",
            "response": {
                "model": "gpt-5.4",
                "input": "hello",
                "instructions": "be concise",
                "tools": [{"type": "function", "name": "shell"}],
            },
        }
    )
    client_ws = _FakeWebSocket(frames=[first])
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert upstream.sent
    sent = json.loads(upstream.sent[0])
    assert sent == {
        "model": "gpt-5.4",
        "input": "hello",
        "instructions": "be concise",
        "tools": [{"type": "function", "name": "shell"}],
        "type": "response.create",
        "event_id": "evt_flatten",
    }


@pytest.mark.asyncio
async def test_ws_opt_in_propagates_upstream_close_code_and_reason(monkeypatch, caplog):
    """Expose upstream close details to Codex instead of swallowing them in debug logs."""

    monkeypatch.setenv("HEADROOM_OPENAI_WS_PROPAGATE_UPSTREAM_CLOSE", "1")
    caplog.set_level(logging.INFO, logger="headroom.proxy")
    upstream = _FakeUpstream(
        [],
        raise_mid_stream=_FakeUpstreamClose(4001, "bad request shape"),
    )
    fake_ws_mod = _make_fake_websockets_module(upstream)

    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        hold_after_initial=True,
    )
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await asyncio.wait_for(
            handler.handle_openai_responses_ws(client_ws),
            timeout=2.0,
        )

    assert client_ws.closed
    assert client_ws.close_code == 4001
    assert client_ws.close_reason == "bad request shape"
    assert "client_close_code=None upstream_close_code=4001" in caplog.text
    assert handler.metrics.termination_causes[-1] == "upstream_error"


@pytest.mark.asyncio
async def test_client_disconnect_cancels_upstream_relay_within_100ms(caplog):
    """**Failing-test-first** scenario from the plan.

    When the client side exits (``receive_text`` raises
    ``WebSocketDisconnect``) while upstream is still open and iterating,
    the upstream relay task must be cancelled and become ``done()``
    quickly. The registry must report no active sessions afterwards.
    """
    # Upstream keeps iterating forever after one event, forcing the
    # upstream-to-client task to block on the iterator. The only way
    # out is a cancel from the handler's orchestration.
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
    ]
    upstream = _FakeUpstream(upstream_events, hold_after_events=True)
    fake_ws_mod = _make_fake_websockets_module(upstream)

    # Client has one initial frame, then disconnects after the server
    # sends the first forwarded event to us.
    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        hold_after_initial=True,
    )
    handler = _DummyOpenAIHandler()

    caplog.set_level(logging.INFO, logger="headroom.proxy")

    # Trigger disconnect shortly after the handler accepts.
    async def _trigger() -> None:
        await asyncio.sleep(0.05)
        client_ws.trigger_disconnect()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        trigger_task = asyncio.create_task(_trigger())
        try:
            await asyncio.wait_for(
                handler.handle_openai_responses_ws(client_ws),
                timeout=2.0,
            )
        finally:
            trigger_task.cancel()
            try:
                await trigger_task
            except asyncio.CancelledError:
                pass

    # Registry must be empty — the finally block deregistered the session.
    assert "client_close_code=1001 upstream_close_code=None" in caplog.text
    assert handler.ws_sessions.active_count() == 0, (
        "session leaked — deregister did not run in outermost finally"
    )
    assert handler.metrics.active_ws_sessions == 0
    # We recorded a session duration (came through deregister path).
    assert handler.metrics.ws_session_durations, (
        "record_ws_session_duration never fired — deregister path broken"
    )
    # And we tagged the cause. For a client-side exit it should be one
    # of: client_disconnect, client_error, upstream_disconnect (if
    # upstream iteration happened to end first in a race).
    cause = handler.metrics.termination_causes[-1]
    assert cause in {
        "client_disconnect",
        "client_error",
        "upstream_disconnect",
    }, f"unexpected cause: {cause}"

    # No codex-ws-* named task should still be running.
    leaked = [
        t
        for t in asyncio.all_tasks()
        if (t.get_name() or "").startswith("codex-ws-") and not t.done()
    ]
    assert leaked == [], f"relay tasks leaked: {[t.get_name() for t in leaked]}"


@pytest.mark.asyncio
@pytest.mark.parametrize(("close_code", "echo_close"), [(1000, False), (None, False), (1000, True)])
async def test_upstream_closes_first_cancels_client_task(close_code, echo_close, caplog):
    """Upstream iterator ends naturally; client task should be cancelled.

    The client is set to block on ``receive_text`` indefinitely; only a
    cancel from the handler's orchestration releases it.
    """
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
    ]
    caplog.set_level(logging.INFO, logger="headroom.proxy")
    upstream = _FakeUpstream(upstream_events, hold_after_events=False, close_code=close_code)
    fake_ws_mod = _make_fake_websockets_module(upstream)

    class EchoCloseWebSocket(_FakeWebSocket):
        async def close(self, code=None, reason=None):
            await super().close(code, reason)
            self.trigger_disconnect()
            await asyncio.sleep(0)  # Let receive_text observe the close handshake.

    websocket_type = EchoCloseWebSocket if echo_close else _FakeWebSocket
    client_ws = websocket_type(
        frames=[_first_frame()],
        hold_after_initial=True,
    )
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await asyncio.wait_for(
            handler.handle_openai_responses_ws(client_ws),
            timeout=2.0,
        )

    assert handler.ws_sessions.active_count() == 0
    # We must still have recorded exactly one session duration.
    assert len(handler.metrics.ws_session_durations) == 1
    assert f"client_close_code=None upstream_close_code={close_code}" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("sent_before_close", [0, 1])
async def test_upstream_close_code_during_send(sent_before_close, caplog):
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    class ClosedDuringSend(_FakeUpstream):
        async def send(self, payload):
            if len(self.sent) == sent_before_close:
                raise ConnectionClosedError(Close(4002, "session closed"), None)
            await super().send(payload)

    upstream = ClosedDuringSend([], hold_after_events=True)
    client = _FakeWebSocket(frames=[_first_frame(), _first_frame()], hold_after_initial=True)
    caplog.set_level(logging.INFO, logger="headroom.proxy")
    with patch.dict(sys.modules, {"websockets": _make_fake_websockets_module(upstream)}):
        await asyncio.wait_for(_DummyOpenAIHandler().handle_openai_responses_ws(client), timeout=2)
    assert "client_close_code=None upstream_close_code=4002" in caplog.text


@pytest.mark.asyncio
async def test_upstream_error_mid_stream_classifies_as_upstream_error():
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
    ]
    upstream = _FakeUpstream(
        upstream_events,
        raise_mid_stream=RuntimeError("boom from upstream"),
    )
    fake_ws_mod = _make_fake_websockets_module(upstream)

    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        hold_after_initial=True,
    )
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await asyncio.wait_for(
            handler.handle_openai_responses_ws(client_ws),
            timeout=2.0,
        )

    assert handler.ws_sessions.active_count() == 0
    assert handler.metrics.termination_causes
    assert handler.metrics.termination_causes[-1] == "upstream_error"


@pytest.mark.asyncio
async def test_response_cancel_frame_is_logged_as_client_cancel_lifecycle():
    """A Codex Ctrl-C maps to response.cancel on the WS stream.

    The proxy should relay it upstream and classify the lifecycle as a
    client-side cancel when no response.completed event follows.
    """
    cancel_frame = json.dumps({"type": "response.cancel", "response_id": "r_1"})
    upstream = _FakeUpstream([], hold_after_events=True)
    fake_ws_mod = _make_fake_websockets_module(upstream)

    client_ws = _FakeWebSocket(
        frames=[_first_frame(), cancel_frame],
        hold_after_initial=True,
    )
    handler = _DummyOpenAIHandler()

    async def _trigger() -> None:
        await asyncio.sleep(0.05)
        client_ws.trigger_disconnect()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        trigger_task = asyncio.create_task(_trigger())
        try:
            await asyncio.wait_for(
                handler.handle_openai_responses_ws(client_ws),
                timeout=2.0,
            )
        finally:
            trigger_task.cancel()
            try:
                await trigger_task
            except asyncio.CancelledError:
                pass

    assert cancel_frame in upstream.sent
    assert handler.metrics.termination_causes[-1] == "client_cancel"
    assert handler.ws_sessions.active_count() == 0


@pytest.mark.asyncio
async def test_upstream_connect_failure_still_deregisters_cleanly():
    """Handshake-phase leak must be impossible: if upstream connect
    raises before relay tasks are created, the session is still
    registered+deregistered cleanly (or never registered). Either way,
    no leak.
    """
    fake_ws_mod = _make_fake_websockets_module(None, connect_error=RuntimeError("upstream refused"))

    client_ws = _FakeWebSocket(frames=[_first_frame()])
    handler = _DummyOpenAIHandler()

    async def _fallback(*args, **kwargs):
        return None

    handler._ws_http_fallback = _fallback  # type: ignore[assignment]

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert handler.ws_sessions.active_count() == 0


@pytest.mark.asyncio
async def test_ws_connect_failure_falls_back_to_http():
    """When every ChatGPT-auth upstream connect attempt fails, the client
    still gets its local 101 immediately, then the request is served via
    the HTTP POST fallback with the first frame after retries exhaust.
    """
    fake_ws_mod = _make_fake_websockets_module(
        None, connect_error=RuntimeError("HTTP 500 from upstream")
    )

    first = _first_frame()
    client_ws = _FakeWebSocket(
        frames=[first],
        headers=_codex_lite_headers(chatgpt=True),
    )
    handler = _DummyOpenAIHandler()

    fallback_calls: list[tuple] = []

    async def _fallback(websocket, body, first_msg_raw, upstream_headers, request_id):
        fallback_calls.append((body, first_msg_raw))

    handler._ws_http_fallback = _fallback  # type: ignore[assignment]

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    # Client was accepted with no upstream window to forward.
    assert client_ws.accepted_headers is None
    # Fallback ran with the first frame.
    assert len(fallback_calls) == 1
    _body, _first_raw = fallback_calls[0]
    expected = json.loads(first)
    expected["response"]["store"] = False
    assert json.loads(_first_raw) == expected
    assert _body == expected
    # Clean teardown.
    assert handler.ws_sessions.active_count() == 0


@pytest.mark.asyncio
async def test_chatgpt_ws_accepts_before_stalled_upstream_connect():
    """ChatGPT-auth sessions must send the local 101 before a stalled
    upstream opening handshake is released.
    """
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
    ]
    first_attempt_started = asyncio.Event()
    release_first_attempt = asyncio.Event()
    connect_calls: list[tuple[tuple, dict]] = []

    async def _connect(*args, **kwargs):
        connect_calls.append((args, dict(kwargs)))
        if len(connect_calls) == 1:
            first_attempt_started.set()
            await release_first_attempt.wait()
            raise RuntimeError("first opening handshake stalled")
        return _FakeUpstream(list(upstream_events))

    fake_ws_mod = MagicMock()
    fake_ws_mod.connect = _connect
    fake_ws_mod.Subprotocol = str

    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers=_codex_lite_headers(chatgpt=True),
    )
    handler = _DummyOpenAIHandler()
    handler.config.retry_max_attempts = 3

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        task = asyncio.create_task(handler.handle_openai_responses_ws(client_ws))
        try:
            await asyncio.wait_for(first_attempt_started.wait(), timeout=0.5)
            await asyncio.wait_for(client_ws.accepted_event.wait(), timeout=0.2)
            assert len(connect_calls) == 1
            assert client_ws.accepted_headers is None
            release_first_attempt.set()
            await asyncio.wait_for(task, timeout=2.0)
        finally:
            release_first_attempt.set()
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    assert handler.ws_sessions.active_count() == 0


@pytest.mark.asyncio
async def test_ws_codex_responses_lite_header_is_not_forwarded_upstream():
    """The WS upstream handshake must drop the Codex lite header only."""
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
    ]
    connect_calls: list[tuple[tuple, dict]] = []
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream, connect_calls=connect_calls)

    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers=_codex_lite_headers(chatgpt=True),
    )
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert len(connect_calls) == 1
    connect_args, connect_kwargs = connect_calls[0]
    assert connect_args[0] == "wss://chatgpt.com/backend-api/codex/responses"
    forwarded_headers = connect_kwargs["additional_headers"]
    assert "X-OpenAI-Internal-Codex-Responses-Lite" not in forwarded_headers
    assert forwarded_headers["ChatGPT-Account-ID"] == "acct-123"
    assert forwarded_headers["X-OpenAI-Debug"] == "keep-me"


@pytest.mark.asyncio
async def test_ws_codex_responses_lite_header_is_not_forwarded_to_fallback():
    """HTTP fallback must inherit the sanitized upstream header copy."""
    fake_ws_mod = _make_fake_websockets_module(
        None,
        connect_error=RuntimeError("HTTP 500 from upstream"),
    )

    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers=_codex_lite_headers(chatgpt=True),
    )
    handler = _DummyOpenAIHandler()

    fallback_calls: list[dict[str, str]] = []

    async def _fallback(websocket, body, first_msg_raw, upstream_headers, request_id):
        fallback_calls.append(dict(upstream_headers))

    handler._ws_http_fallback = _fallback  # type: ignore[assignment]

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert len(fallback_calls) == 1
    forwarded_headers = fallback_calls[0]
    assert "X-OpenAI-Internal-Codex-Responses-Lite" not in forwarded_headers
    assert forwarded_headers["ChatGPT-Account-ID"] == "acct-123"
    assert forwarded_headers["X-OpenAI-Debug"] == "keep-me"


@pytest.mark.asyncio
async def test_ws_without_codex_lite_preserves_adjacent_headers_and_api_key_route():
    """Requests without the lite header keep adjacent OpenAI headers intact."""
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
    ]
    connect_calls: list[tuple[tuple, dict]] = []
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream, connect_calls=connect_calls)

    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers={
            "authorization": "Bearer test",
            "OpenAI-Beta": "responses=v1",
            "X-OpenAI-Debug": "keep-me",
        },
    )
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert len(connect_calls) == 1
    connect_args, connect_kwargs = connect_calls[0]
    assert connect_args[0] == "wss://api.openai.com/v1/responses"
    forwarded_headers = connect_kwargs["additional_headers"]
    assert "responses=v1" in forwarded_headers["OpenAI-Beta"]
    assert "responses_websockets=2026-02-06" in forwarded_headers["OpenAI-Beta"]
    assert forwarded_headers["X-OpenAI-Debug"] == "keep-me"
    assert "ChatGPT-Account-ID" not in forwarded_headers


@pytest.mark.asyncio
async def test_ws_first_frame_strips_codex_lite_metadata_mirror():
    """Codex mirrors the lite header into response.create's client_metadata
    (regression for #1523): stripping the handshake header alone is not
    enough, upstream rejects gpt-5.x when the frame-body mirror survives.
    """
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)

    first_frame = json.dumps(
        {
            "type": "response.create",
            "response": {
                "model": "gpt-5.5",
                "input": "hi",
                "client_metadata": {
                    "thread_id": "t_1",
                    "ws_request_header_x_openai_internal_codex_responses_lite": True,
                },
            },
        }
    )
    client_ws = _FakeWebSocket(
        frames=[first_frame],
        headers=_codex_lite_headers(chatgpt=True),
    )
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert len(upstream.sent) == 1
    sent_body = json.loads(upstream.sent[0])
    client_metadata = sent_body["response"]["client_metadata"]
    assert "ws_request_header_x_openai_internal_codex_responses_lite" not in client_metadata
    # Sibling metadata must survive the strip.
    assert client_metadata["thread_id"] == "t_1"


def _patch_public_dns(
    monkeypatch,
    host: str = "opencode.ai",
    addresses: tuple[str, ...] = ("93.184.216.34",),
) -> None:
    real_getaddrinfo = socket.getaddrinfo

    def fake_getaddrinfo(hostname, port, *args, **kwargs):
        if hostname == host:
            results = []
            for address in addresses:
                if ":" in address:
                    sockaddr = (address, port or 443, 0, 0)
                    family = socket.AF_INET6
                else:
                    sockaddr = (address, port or 443)
                    family = socket.AF_INET
                results.append((family, socket.SOCK_STREAM, 6, "", sockaddr))
            return results
        return real_getaddrinfo(hostname, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)


class _FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def __getattr__(self, name):
        return getattr(time, name)


class _FakeAsyncioProxy:
    def __init__(self, clock: _FakeClock) -> None:
        self.clock = clock

    async def sleep(self, seconds: float) -> None:
        self.clock.advance(seconds)

    def __getattr__(self, name):
        return getattr(asyncio, name)


def _patch_fake_clock(monkeypatch, clock: _FakeClock) -> None:
    import headroom.proxy.upstream_guard as upstream_guard

    monkeypatch.setattr(openai_module, "time", clock)
    monkeypatch.setattr(upstream_guard, "time", clock)
    monkeypatch.setattr(openai_module, "asyncio", _FakeAsyncioProxy(clock))


@pytest.mark.asyncio
async def test_api_key_ws_honors_custom_base_url_and_original_path(monkeypatch):
    """OpenCode routes non-OpenAI models over WS with x-headroom-base-url.

    The handshake must use the client-selected upstream and original path,
    not api.openai.com, while keeping the client's credential and stripping
    Headroom's internal routing headers.
    """
    _patch_public_dns(monkeypatch)
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
    ]
    upstream = _FakeUpstream(upstream_events)
    connect_calls: list[tuple[tuple, dict]] = []
    fake_ws_mod = _make_fake_websockets_module(upstream, connect_calls=connect_calls)
    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers={
            "authorization": "Bearer st-test",
            "x-headroom-base-url": "https://opencode.ai",
            "x-headroom-original-path": "/inference/go/openai/v1/responses",
        },
    )
    client_ws.url = SimpleNamespace(path="/v1/responses", query="foo=1")
    handler = _DummyOpenAIHandler()
    handler.config.openai_extra_headers = {"x-operator-secret": "should-not-leak"}

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert len(connect_calls) == 1
    assert connect_calls[0][0][0] == "wss://opencode.ai/inference/go/openai/v1/responses?foo=1"
    assert connect_calls[0][1]["host"] == "93.184.216.34"
    sent_headers = {
        key.lower(): value for key, value in dict(connect_calls[0][1]["additional_headers"]).items()
    }
    assert sent_headers["authorization"] == "Bearer st-test"
    assert "x-headroom-base-url" not in sent_headers
    assert "x-headroom-original-path" not in sent_headers
    assert "x-operator-secret" not in sent_headers


@pytest.mark.asyncio
async def test_api_key_ws_custom_base_url_does_not_inject_operator_openai_key(monkeypatch):
    _patch_public_dns(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-operator-secret")
    upstream = _FakeUpstream(
        [
            json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
            json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
        ]
    )
    connect_calls: list[tuple[tuple, dict]] = []
    fake_ws_mod = _make_fake_websockets_module(upstream, connect_calls=connect_calls)
    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers={
            "x-headroom-base-url": "https://opencode.ai",
            "x-headroom-original-path": "/inference/go/openai/v1/responses",
        },
    )
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    sent_headers = {
        key.lower(): value for key, value in dict(connect_calls[0][1]["additional_headers"]).items()
    }
    assert "authorization" not in sent_headers


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "base_url",
    ["https://opencode.ai:bad", "gateway.example", "", "   "],
)
async def test_api_key_ws_rejects_malformed_custom_base_url(base_url):
    upstream = _FakeUpstream([])
    connect_calls: list[tuple[tuple, dict]] = []
    fake_ws_mod = _make_fake_websockets_module(upstream, connect_calls=connect_calls)
    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers={
            "authorization": "Bearer st-test",
            "x-headroom-base-url": base_url,
        },
    )
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert connect_calls == []
    assert client_ws.closed is True
    assert client_ws.close_code == 1008
    assert client_ws.close_reason == "invalid upstream base URL"


@pytest.mark.asyncio
async def test_api_key_ws_tries_next_pinned_address_after_connect_failure(monkeypatch):
    ipv4 = "93.184.216.34"
    ipv6 = "2606:2800:220:1:248:1893:25c8:1946"
    _patch_public_dns(monkeypatch, addresses=(ipv4, ipv6))
    upstream = _FakeUpstream(
        [
            json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
            json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
        ]
    )
    connect_calls: list[tuple[tuple, dict]] = []
    fake_ws_mod = _make_fake_websockets_module(
        upstream,
        connect_calls=connect_calls,
        connect_error_by_host={ipv4: OSError("network unreachable")},
    )
    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers={
            "authorization": "Bearer st-test",
            "x-headroom-base-url": "https://opencode.ai",
            "x-headroom-original-path": "/inference/go/openai/v1/responses",
        },
    )
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert [call[1].get("host") for call in connect_calls] == [ipv4, ipv6]
    assert len(upstream.sent) == 1


@pytest.mark.asyncio
async def test_api_key_ws_prefers_validated_ipv4_over_ipv6_timeouts(monkeypatch):
    ipv6_one = "2606:2800:220:1:248:1893:25c8:1946"
    ipv6_two = "2001:4860:4860::8888"
    ipv4 = "93.184.216.34"
    _patch_public_dns(monkeypatch, addresses=(ipv6_one, ipv6_two, ipv4))
    upstream = _FakeUpstream(
        [
            json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
            json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
        ]
    )
    connect_calls: list[tuple[tuple, dict]] = []
    fake_ws_mod = _make_fake_websockets_module(
        upstream,
        connect_calls=connect_calls,
        connect_error_by_host={
            ipv6_one: TimeoutError("ipv6 timeout"),
            ipv6_two: TimeoutError("ipv6 timeout"),
        },
    )
    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers={
            "authorization": "Bearer st-test",
            "x-headroom-base-url": "https://opencode.ai",
            "x-headroom-original-path": "/inference/go/openai/v1/responses",
        },
    )
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert [call[1].get("host") for call in connect_calls] == [ipv4]
    assert len(upstream.sent) == 1


@pytest.mark.asyncio
async def test_api_key_ws_retries_three_a_records_within_pin_lifetime(monkeypatch):
    stalled_one = "93.184.216.34"
    stalled_two = "93.184.216.35"
    working = "93.184.216.36"
    _patch_public_dns(monkeypatch, addresses=(stalled_one, stalled_two, working))
    clock = _FakeClock()
    _patch_fake_clock(monkeypatch, clock)
    upstream = _FakeUpstream(
        [
            json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
            json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
        ]
    )
    connect_calls: list[tuple[tuple, dict]] = []
    cancelled: list[str] = []
    fake_ws_mod = _make_fake_websockets_module(
        upstream,
        connect_calls=connect_calls,
        stall_hosts={stalled_one, stalled_two},
        success_latency_by_host={working: 0.1},
        cancelled_hosts=cancelled,
        fake_clock=clock,
    )
    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers={
            "authorization": "Bearer st-test",
            "x-headroom-base-url": "https://opencode.ai",
            "x-headroom-original-path": "/inference/go/openai/v1/responses",
        },
    )
    handler = _DummyOpenAIHandler()
    handler.config.retry_base_delay_ms = 5000
    handler.config.retry_max_delay_ms = 5000

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert [call[1].get("host") for call in connect_calls] == [
        stalled_one,
        stalled_two,
        working,
    ]
    assert client_ws.accepted_event.is_set()
    assert clock.now < 1010.0
    assert set(cancelled) == {stalled_one, stalled_two}
    assert len(upstream.sent) == 1


@pytest.mark.asyncio
async def test_api_key_ws_interleaves_reachable_ipv6_between_ipv4_timeouts(monkeypatch):
    ipv6_working = "2606:2800:220:1:248:1893:25c8:1946"
    ipv4_one = "93.184.216.34"
    ipv4_two = "93.184.216.35"
    _patch_public_dns(monkeypatch, addresses=(ipv6_working, ipv4_one, ipv4_two))
    clock = _FakeClock()
    _patch_fake_clock(monkeypatch, clock)
    upstream = _FakeUpstream(
        [
            json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
            json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
        ]
    )
    connect_calls: list[tuple[tuple, dict]] = []
    cancelled: list[str] = []
    fake_ws_mod = _make_fake_websockets_module(
        upstream,
        connect_calls=connect_calls,
        stall_hosts={ipv4_one, ipv4_two},
        success_latency_by_host={ipv6_working: 0.1},
        cancelled_hosts=cancelled,
        fake_clock=clock,
    )
    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers={
            "authorization": "Bearer st-test",
            "x-headroom-base-url": "https://opencode.ai",
            "x-headroom-original-path": "/inference/go/openai/v1/responses",
        },
    )
    handler = _DummyOpenAIHandler()
    handler.config.retry_base_delay_ms = 5000
    handler.config.retry_max_delay_ms = 5000

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert [call[1].get("host") for call in connect_calls] == [ipv4_one, ipv6_working]
    assert client_ws.accepted_event.is_set()
    assert clock.now < 1010.0
    assert cancelled == [ipv4_one]
    assert len(upstream.sent) == 1


@pytest.mark.asyncio
async def test_api_key_ws_stalled_ipv6_does_not_block_working_ipv4(monkeypatch):
    ipv4_one = "93.184.216.34"
    ipv4_two = "93.184.216.35"
    ipv6_stalled = "2606:2800:220:1:248:1893:25c8:1946"
    _patch_public_dns(monkeypatch, addresses=(ipv4_one, ipv4_two, ipv6_stalled))
    clock = _FakeClock()
    _patch_fake_clock(monkeypatch, clock)
    upstream = _FakeUpstream(
        [
            json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
            json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
        ]
    )
    connect_calls: list[tuple[tuple, dict]] = []
    cancelled: list[str] = []
    fake_ws_mod = _make_fake_websockets_module(
        upstream,
        connect_calls=connect_calls,
        connect_error_by_host={ipv4_one: ConnectionRefusedError("refused")},
        stall_hosts={ipv6_stalled},
        success_latency_by_host={ipv4_two: 0.1},
        cancelled_hosts=cancelled,
        fake_clock=clock,
    )
    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers={
            "authorization": "Bearer st-test",
            "x-headroom-base-url": "https://opencode.ai",
            "x-headroom-original-path": "/inference/go/openai/v1/responses",
        },
    )
    handler = _DummyOpenAIHandler()
    handler.config.retry_base_delay_ms = 5000
    handler.config.retry_max_delay_ms = 5000

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert [call[1].get("host") for call in connect_calls] == [
        ipv4_one,
        ipv6_stalled,
        ipv4_two,
    ]
    assert client_ws.accepted_event.is_set()
    assert clock.now < 1010.0
    assert cancelled == [ipv6_stalled]
    assert len(upstream.sent) == 1


@pytest.mark.asyncio
async def test_api_key_ws_defers_retry_for_active_address(monkeypatch):
    ipv4 = "93.184.216.34"
    _patch_public_dns(monkeypatch, addresses=(ipv4,))
    clock = _FakeClock()
    _patch_fake_clock(monkeypatch, clock)
    upstream = _FakeUpstream(
        [
            json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
            json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
        ]
    )
    connect_calls: list[tuple[tuple, dict]] = []
    started = asyncio.Event()
    fail_first = asyncio.Event()
    attempts = 0
    fake_ws_mod = MagicMock()

    class _FakeConnect:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        def __await__(self):
            return self._run().__await__()

        async def _run(self):
            nonlocal attempts
            attempts += 1
            connect_calls.append((self.args, dict(self.kwargs)))
            if attempts == 1:
                started.set()
                await fail_first.wait()
                raise OSError("upgrade reset")
            return upstream

        def process_redirect(self, exc):
            return exc

    fake_ws_mod.connect = _FakeConnect
    fake_ws_mod.Subprotocol = str
    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers={
            "authorization": "Bearer st-test",
            "x-headroom-base-url": "https://opencode.ai",
            "x-headroom-original-path": "/inference/go/openai/v1/responses",
        },
    )
    handler = _DummyOpenAIHandler()
    handler.config.retry_max_attempts = 3

    async def _release_first():
        await started.wait()
        await asyncio.sleep(0.01)
        fail_first.set()

    releaser = asyncio.create_task(_release_first())
    try:
        with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
            await handler.handle_openai_responses_ws(client_ws)
    finally:
        releaser.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await releaser

    assert len(connect_calls) == 2
    assert [call[1].get("host") for call in connect_calls] == [ipv4, ipv4]
    assert client_ws.accepted_event.is_set()
    assert len(upstream.sent) == 1


@pytest.mark.asyncio
async def test_api_key_ws_cancellation_drains_pinned_dial(monkeypatch):
    ipv4 = "93.184.216.34"
    _patch_public_dns(monkeypatch, addresses=(ipv4,))
    started = asyncio.Event()
    release = asyncio.Event()
    cancelled = False
    connections_returned = 0
    fake_ws_mod = MagicMock()

    class _FakeConnect:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        def __await__(self):
            return self._run().__await__()

        async def _run(self):
            nonlocal cancelled, connections_returned
            started.set()
            try:
                await release.wait()
                connections_returned += 1
                return _FakeUpstream([])
            except asyncio.CancelledError:
                cancelled = True
                raise

        def process_redirect(self, exc):
            return exc

    fake_ws_mod.connect = _FakeConnect
    fake_ws_mod.Subprotocol = str
    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers={
            "authorization": "Bearer st-test",
            "x-headroom-base-url": "https://opencode.ai",
            "x-headroom-original-path": "/inference/go/openai/v1/responses",
        },
    )
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        task = asyncio.create_task(handler.handle_openai_responses_ws(client_ws))
        await asyncio.wait_for(started.wait(), timeout=1.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()
        await asyncio.sleep(0)

    assert cancelled is True
    assert connections_returned == 0


@pytest.mark.asyncio
async def test_api_key_ws_slow_loser_close_does_not_block_acceptance(monkeypatch):
    ipv4_one = "93.184.216.34"
    ipv4_two = "93.184.216.35"
    _patch_public_dns(monkeypatch, addresses=(ipv4_one, ipv4_two))
    clock = _FakeClock()
    _patch_fake_clock(monkeypatch, clock)
    second_started = asyncio.Event()
    close_release = asyncio.Event()

    class _SlowCloseUpstream(_FakeUpstream):
        def __init__(self) -> None:
            super().__init__(
                [
                    json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
                    json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
                ]
            )
            self.closed = False

        async def close(self) -> None:
            await close_release.wait()
            self.closed = True

    first_connection = _SlowCloseUpstream()
    second_connection = _SlowCloseUpstream()
    connect_calls: list[tuple[tuple, dict]] = []
    fake_ws_mod = MagicMock()

    class _FakeConnect:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        def __await__(self):
            return self._run().__await__()

        async def _run(self):
            host = self.kwargs.get("host")
            connect_calls.append((self.args, dict(self.kwargs)))
            if host == ipv4_one:
                await second_started.wait()
                return first_connection
            if host == ipv4_two:
                second_started.set()
                return second_connection
            raise AssertionError(f"unexpected host {host}")

        def process_redirect(self, exc):
            return exc

    fake_ws_mod.connect = _FakeConnect
    fake_ws_mod.Subprotocol = str
    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers={
            "authorization": "Bearer st-test",
            "x-headroom-base-url": "https://opencode.ai",
            "x-headroom-original-path": "/inference/go/openai/v1/responses",
        },
    )
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        task = asyncio.create_task(handler.handle_openai_responses_ws(client_ws))
        await asyncio.wait_for(client_ws.accepted_event.wait(), timeout=1.0)
        assert not close_release.is_set()
        assert not first_connection.closed
        assert not second_connection.closed
        close_release.set()
        await asyncio.wait_for(task, timeout=1.0)

    assert first_connection.closed is True
    assert second_connection.closed is True
    assert len(first_connection.sent) + len(second_connection.sent) == 1
    assert clock.now < 1010.0


@pytest.mark.asyncio
async def test_api_key_ws_three_stalled_attempts_fall_back_before_pin_expiry(monkeypatch):
    ipv4 = "93.184.216.34"
    _patch_public_dns(monkeypatch, addresses=(ipv4,))
    clock = _FakeClock()
    _patch_fake_clock(monkeypatch, clock)
    connect_calls: list[tuple[tuple, dict]] = []
    fake_ws_mod = _make_fake_websockets_module(
        None,
        connect_calls=connect_calls,
        connect_error_by_host={ipv4: TimeoutError("stalled")},
        fake_clock=clock,
    )
    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers={
            "authorization": "Bearer st-test",
            "x-headroom-base-url": "https://opencode.ai",
            "x-headroom-original-path": "/inference/go/openai/v1/responses",
        },
    )
    handler = _DummyOpenAIHandler()
    handler.config.retry_max_attempts = 3
    captured: dict[str, str | None] = {}

    async def _fallback(
        websocket,
        body,
        first_msg_raw,
        upstream_headers,
        request_id,
        *,
        http_url_override=None,
    ):
        captured["url"] = http_url_override
        captured["authorization"] = upstream_headers.get("authorization") or upstream_headers.get(
            "Authorization"
        )
        return (0, 0, 0, 0, 0, True)

    handler._ws_http_fallback = _fallback  # type: ignore[assignment]

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert len(connect_calls) == 3
    assert captured["url"] == "https://opencode.ai/inference/go/openai/v1/responses"
    assert captured["authorization"] == "Bearer st-test"
    assert client_ws.accepted_event.is_set()
    assert clock.now < 1060.0


@pytest.mark.asyncio
async def test_api_key_ws_six_overlapping_dials_keep_full_handshake_budget(monkeypatch):
    addresses = [f"93.184.216.{index}" for index in range(30, 36)]
    working = addresses[-1]
    _patch_public_dns(monkeypatch, addresses=tuple(addresses))
    clock = _FakeClock()
    _patch_fake_clock(monkeypatch, clock)
    upstream = _FakeUpstream(
        [
            json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
            json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
        ]
    )
    connect_calls: list[tuple[tuple, dict]] = []
    cancelled: list[str] = []
    open_timeouts: dict[str, float] = {}
    fake_ws_mod = MagicMock()

    class _FakeConnect:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        def __await__(self):
            return self._run().__await__()

        async def _run(self):
            host = self.kwargs.get("host")
            timeout = float(self.kwargs.get("open_timeout", 0) or 0)
            connect_calls.append((self.args, dict(self.kwargs)))
            open_timeouts[str(host)] = timeout
            if host != working:
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled.append(str(host))
                    raise
            if timeout < 8.0:
                clock.advance(timeout)
                raise TimeoutError("handshake budget too short")
            clock.advance(8.0)
            return upstream

        def process_redirect(self, exc):
            return exc

    fake_ws_mod.connect = _FakeConnect
    fake_ws_mod.Subprotocol = str
    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers={
            "authorization": "Bearer st-test",
            "x-headroom-base-url": "https://opencode.ai",
            "x-headroom-original-path": "/inference/go/openai/v1/responses",
        },
    )
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert [call[1].get("host") for call in connect_calls] == addresses
    assert open_timeouts[working] >= 8.0
    assert client_ws.accepted_event.is_set()
    assert clock.now < 1010.0
    assert set(cancelled) == set(addresses[:-1])
    assert len(upstream.sent) == 1


@pytest.mark.asyncio
async def test_api_key_ws_expired_upstream_pin_fails_closed(monkeypatch):
    from headroom.proxy.upstream_guard import UpstreamPin

    _patch_public_dns(monkeypatch)
    monkeypatch.setattr(
        openai_module,
        "guarded_pin",
        lambda host: UpstreamPin(("93.184.216.34",), 0.0),
    )
    upstream = _FakeUpstream([])
    connect_calls: list[tuple[tuple, dict]] = []
    fake_ws_mod = _make_fake_websockets_module(upstream, connect_calls=connect_calls)
    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers={
            "authorization": "Bearer st-test",
            "x-headroom-base-url": "https://opencode.ai",
            "x-headroom-original-path": "/inference/go/openai/v1/responses",
        },
    )
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert connect_calls == []
    assert client_ws.closed is True
    assert client_ws.close_code == 1008
    assert client_ws.close_reason == "upstream pin expired"


@pytest.mark.asyncio
async def test_api_key_ws_custom_upstream_refuses_redirects(monkeypatch):
    _patch_public_dns(monkeypatch)
    upstream = _FakeUpstream(
        [
            json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
            json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
        ]
    )
    connect_calls: list[tuple[tuple, dict]] = []
    connect_classes: list[type] = []
    fake_ws_mod = _make_fake_websockets_module(
        upstream,
        connect_calls=connect_calls,
        connect_classes=connect_classes,
    )
    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers={
            "authorization": "Bearer st-test",
            "x-headroom-base-url": "https://opencode.ai",
            "x-headroom-original-path": "/inference/go/openai/v1/responses",
        },
    )
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert len(connect_classes) == 1
    assert issubclass(connect_classes[0], fake_ws_mod.connect)
    sentinel = RuntimeError("redirect")
    assert connect_classes[0].process_redirect(None, sentinel) is sentinel


@pytest.mark.asyncio
async def test_websocket_no_redirect_connect_refuses_real_redirect():
    import websockets
    import websockets.exceptions

    connect_cls = openai_module._websocket_no_redirect_connect(websockets)
    invalid_status = getattr(websockets.exceptions, "InvalidStatus", None)
    if connect_cls is None or invalid_status is None:
        pytest.skip("websockets connect class does not expose process_redirect")
    second_contacted = asyncio.Event()
    target_port_holder: list[int] = []

    async def target_handler(reader, writer):
        second_contacted.set()
        await reader.readuntil(b"\r\n\r\n")
        writer.write(b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\n\r\n")
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    async def redirect_handler(reader, writer):
        await reader.readuntil(b"\r\n\r\n")
        location = f"ws://127.0.0.1:{target_port_holder[0]}/target"
        writer.write(
            (
                "HTTP/1.1 302 Found\r\n"
                f"Location: {location}\r\n"
                "Content-Length: 0\r\n"
                "Connection: close\r\n\r\n"
            ).encode()
        )
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    target_server = await asyncio.start_server(target_handler, "127.0.0.1", 0)
    target_port_holder.append(target_server.sockets[0].getsockname()[1])
    redirect_server = await asyncio.start_server(redirect_handler, "127.0.0.1", 0)
    redirect_port = redirect_server.sockets[0].getsockname()[1]
    async with target_server, redirect_server:
        with pytest.raises(invalid_status):
            await connect_cls(
                f"ws://127.0.0.1:{redirect_port}/start",
                open_timeout=2,
            )
    assert not second_contacted.is_set()


@pytest.mark.asyncio
async def test_api_key_ws_custom_upstream_fails_closed_without_redirect_support(
    monkeypatch,
):
    _patch_public_dns(monkeypatch)
    monkeypatch.setattr(
        openai_module,
        "_websocket_no_redirect_connect",
        lambda websockets_module: None,
    )
    upstream = _FakeUpstream([])
    connect_calls: list[tuple[tuple, dict]] = []
    fake_ws_mod = _make_fake_websockets_module(upstream, connect_calls=connect_calls)
    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers={
            "authorization": "Bearer st-test",
            "x-headroom-base-url": "https://opencode.ai",
            "x-headroom-original-path": "/inference/go/openai/v1/responses",
        },
    )
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert connect_calls == []
    assert client_ws.closed is True
    assert client_ws.close_code == 1008
    assert client_ws.close_reason == "cannot enforce websocket redirect policy"


def test_websocket_no_redirect_connect_falls_back_to_asyncio_connector(monkeypatch):
    import types

    class _LegacyConnect:
        pass

    class _AsyncioConnect:
        pass

    fake_ws = types.ModuleType("websockets")
    fake_ws.connect = _LegacyConnect
    fake_asyncio = types.ModuleType("websockets.asyncio")
    fake_client = types.ModuleType("websockets.asyncio.client")
    fake_client.connect = _AsyncioConnect
    fake_asyncio.client = fake_client
    fake_ws.asyncio = fake_asyncio
    monkeypatch.setitem(sys.modules, "websockets", fake_ws)
    monkeypatch.setitem(sys.modules, "websockets.asyncio", fake_asyncio)
    monkeypatch.setitem(sys.modules, "websockets.asyncio.client", fake_client)

    assert openai_module._websocket_no_redirect_connect(fake_ws) is _AsyncioConnect


def test_websocket_no_redirect_connect_overrides_asyncio_connector_hook(monkeypatch):
    import types

    class _LegacyConnect:
        pass

    class _AsyncioConnect:
        def process_redirect(self, exc):
            return "redirect-followed"

    fake_ws = types.ModuleType("websockets")
    fake_ws.connect = _LegacyConnect
    fake_asyncio = types.ModuleType("websockets.asyncio")
    fake_client = types.ModuleType("websockets.asyncio.client")
    fake_client.connect = _AsyncioConnect
    fake_asyncio.client = fake_client
    fake_ws.asyncio = fake_asyncio
    monkeypatch.setitem(sys.modules, "websockets", fake_ws)
    monkeypatch.setitem(sys.modules, "websockets.asyncio", fake_asyncio)
    monkeypatch.setitem(sys.modules, "websockets.asyncio.client", fake_client)

    result = openai_module._websocket_no_redirect_connect(fake_ws)
    assert result is not None
    assert issubclass(result, _AsyncioConnect)
    sentinel = RuntimeError("redirect")
    assert result.process_redirect(None, sentinel) is sentinel


@pytest.mark.asyncio
async def test_api_key_ws_http_fallback_stays_on_custom_upstream(monkeypatch):
    _patch_public_dns(monkeypatch)
    fake_ws_mod = _make_fake_websockets_module(None, connect_error=RuntimeError("upgrade rejected"))
    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers={
            "authorization": "Bearer st-test",
            "x-headroom-base-url": "https://opencode.ai",
            "x-headroom-original-path": "/inference/go/openai/v1/responses",
        },
    )
    client_ws.url = SimpleNamespace(path="/v1/responses", query="foo=1")
    handler = _DummyOpenAIHandler()
    captured: dict[str, str | None] = {}

    async def _fallback(
        websocket,
        body,
        first_msg_raw,
        upstream_headers,
        request_id,
        *,
        http_url_override=None,
    ):
        captured["url"] = http_url_override
        captured["authorization"] = upstream_headers.get("authorization") or upstream_headers.get(
            "Authorization"
        )
        return (0, 0, 0, 0, 0, True)

    handler._ws_http_fallback = _fallback  # type: ignore[assignment]

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert captured["url"] == "https://opencode.ai/inference/go/openai/v1/responses?foo=1"
    assert captured["authorization"] == "Bearer st-test"


@pytest.mark.asyncio
@pytest.mark.parametrize("scheme,ws_scheme", [("https", "wss"), ("http", "ws")])
async def test_api_key_ws_scheme_conversion_keeps_nested_urls(monkeypatch, scheme, ws_scheme):
    """Only the leading scheme changes; URLs nested in path or query are route data."""
    _patch_public_dns(monkeypatch)
    connect_calls: list[tuple[tuple, dict]] = []
    fake_ws_mod = _make_fake_websockets_module(
        None, connect_calls=connect_calls, connect_error=RuntimeError("upgrade rejected")
    )
    nested = "/http://relay.example/https://relay.example"
    query = "x=ws://relay.example/a&x=wss://relay.example/b"
    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers={
            "authorization": "Bearer st-test",
            "x-headroom-base-url": f"{scheme}://opencode.ai{nested}",
        },
    )
    client_ws.url = SimpleNamespace(path="/v1/responses", query=query)
    handler = _DummyOpenAIHandler()
    fallback_urls: list[str | None] = []

    async def _fallback(*args, http_url_override=None):
        fallback_urls.append(http_url_override)
        return (0, 0, 0, 0, 0, True)

    handler._ws_http_fallback = _fallback  # type: ignore[assignment]

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    route = f"opencode.ai{nested}/v1/responses?{query}"
    assert connect_calls[0][0][0] == f"{ws_scheme}://{route}"
    assert fallback_urls == [f"{scheme}://{route}"]


@pytest.mark.asyncio
async def test_api_key_ws_rejects_unsafe_custom_base_url(monkeypatch):
    monkeypatch.setenv("HEADROOM_ALLOWED_BASE_URLS", "")
    upstream = _FakeUpstream([])
    connect_calls: list[tuple[tuple, dict]] = []
    fake_ws_mod = _make_fake_websockets_module(upstream, connect_calls=connect_calls)
    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers={
            "authorization": "Bearer st-test",
            "x-headroom-base-url": "http://169.254.169.254",
        },
    )
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert connect_calls == []
    assert client_ws.closed is True
    assert client_ws.close_code == 1008
    assert client_ws.close_reason == "unsafe upstream base URL"


@pytest.mark.asyncio
async def test_api_key_ws_connect_happens_before_accept():
    """API-key sessions keep the upstream connect before the client 101,
    so OpenAI's x-codex-* handshake headers remain attachable there.
    """
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
    ]
    call_log: list[str] = []
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream, call_log=call_log)

    client_ws = _FakeWebSocket(frames=[_first_frame()], call_log=call_log)
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert "connect" in call_log and "accept" in call_log
    assert call_log.index("connect") < call_log.index("accept"), (
        f"connect must precede accept, got {call_log}"
    )


@pytest.mark.asyncio
async def test_ws_forwards_codex_headers_to_client_accept():
    """OpenAI's x-codex-* subscription window from the upstream WS
    handshake must be forwarded onto the client-facing 101 (and only
    that subset — never set-cookie/authorization), and Python /stats
    state must be refreshed.
    """
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
    ]
    # Include duplicate set-cookie to ensure raw_items() is used (a plain
    # dict-style .items() on real websockets Headers raises on dupes).
    handshake_headers = [
        ("x-codex-primary-used-percent", "42"),
        ("X-Codex-Primary-Window-Minutes", "300"),
        ("set-cookie", "a=1"),
        ("set-cookie", "b=2"),
        ("authorization", "Bearer leak"),
    ]
    upstream = _FakeUpstream(upstream_events, response_headers=handshake_headers)
    fake_ws_mod = _make_fake_websockets_module(upstream)

    client_ws = _FakeWebSocket(frames=[_first_frame()])
    handler = _DummyOpenAIHandler()

    captured: dict = {}

    def _fake_state():
        class _S:
            def update_from_headers(self, headers):
                captured.update(headers)

        return _S()

    with (
        patch.dict(sys.modules, {"websockets": fake_ws_mod}),
        patch(
            "headroom.subscription.codex_rate_limits.get_codex_rate_limit_state",
            _fake_state,
        ),
    ):
        await handler.handle_openai_responses_ws(client_ws)

    assert client_ws.accepted_headers is not None
    names = {name.decode("latin-1").lower() for name, _ in client_ws.accepted_headers}
    assert names == {"x-codex-primary-used-percent", "x-codex-primary-window-minutes"}
    assert "set-cookie" not in names
    assert "authorization" not in names
    # Original-case names preserved on the wire.
    sent = {name.decode("latin-1") for name, _ in client_ws.accepted_headers}
    assert "X-Codex-Primary-Window-Minutes" in sent
    # Python /stats state refreshed with the same x-codex-* subset.
    assert captured == {
        "x-codex-primary-used-percent": "42",
        "X-Codex-Primary-Window-Minutes": "300",
    }


@pytest.mark.asyncio
async def test_ws_first_frame_timeout_after_connect_closes_upstream():
    """If the client never sends its first frame after we connected, the
    upstream WS must be closed (no leak) and the session deregistered.
    """
    upstream = _FakeUpstream([], hold_after_events=True)
    fake_ws_mod = _make_fake_websockets_module(upstream)

    # No frames + hold => receive_text blocks until disconnect; we force a
    # short first-frame timeout so the handler hits the timeout branch.
    client_ws = _FakeWebSocket(frames=[], hold_after_initial=True)
    handler = _DummyOpenAIHandler()

    with (
        patch.dict(sys.modules, {"websockets": fake_ws_mod}),
        patch(
            "headroom.proxy.handlers.openai.WS_FIRST_FRAME_TIMEOUT_SECONDS",
            0.05,
        ),
    ):
        await asyncio.wait_for(
            handler.handle_openai_responses_ws(client_ws),
            timeout=2.0,
        )

    assert upstream.closed, "upstream not closed on first-frame timeout"
    assert client_ws.closed and client_ws.close_code == 1001
    assert handler.ws_sessions.active_count() == 0


@pytest.mark.asyncio
async def test_many_concurrent_sessions_cleanly_drained():
    """50 concurrent sessions: all drain; registry and named tasks go to 0."""
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
    ]

    async def run_one() -> None:
        upstream = _FakeUpstream(list(upstream_events))
        fake_ws_mod = _make_fake_websockets_module(upstream)
        client_ws = _FakeWebSocket(frames=[_first_frame()])
        handler = _DummyOpenAIHandler()
        with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
            await handler.handle_openai_responses_ws(client_ws)
        assert handler.ws_sessions.active_count() == 0

    await asyncio.gather(*[run_one() for _ in range(50)])

    # Global check: no codex-ws-* named task remains.
    leaked = [
        t
        for t in asyncio.all_tasks()
        if (t.get_name() or "").startswith("codex-ws-") and not t.done()
    ]
    assert leaked == []


@pytest.mark.asyncio
async def test_ws_upstream_connect_allows_large_frames_and_no_pong_deadline():
    """The upstream WS must accept arbitrarily large frames and never impose a
    pong deadline.

    Image-generation turns expose two failure modes the relay was previously
    blind to: (1) the render phase goes silent for 20-60s with no data frames,
    so a 20s pong deadline false-kills the healthy upstream mid-render; and
    (2) the finished image arrives inline as a single base64 frame larger than
    the websockets default 1 MiB cap, raising ``PayloadTooBig`` just as it
    lands. Pin the connect kwargs so neither regresses.
    """
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)

    captured: dict = {}
    inner_connect = fake_ws_mod.connect

    async def _capturing_connect(*args, **kwargs):
        captured.update(kwargs)
        return await inner_connect(*args, **kwargs)

    fake_ws_mod.connect = _capturing_connect

    client_ws = _FakeWebSocket(frames=[_first_frame()])
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert captured.get("max_size") is None, "upstream frame size must be uncapped"
    assert captured.get("ping_timeout") is None, "upstream must not impose a pong deadline"


@pytest.mark.asyncio
async def test_ws_recognized_client_with_real_path_is_not_restamped():
    """A WS caller that already classifies on a real request path is not stamped."""
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)

    client_ws = _FakeWebSocket(frames=[_first_frame()])
    # A non-empty url path (so the handler does not fall back to the default)
    # and a recognized codex UA (so should_stamp_codex_client returns False).
    client_ws.url = SimpleNamespace(path="/v1/responses")
    client_ws.headers = {"authorization": "Bearer test", "user-agent": "codex-cli/0.5"}
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    # The forwarded handshake headers must not carry a proxy-injected x-client:
    # the caller already self-identifies via its User-Agent.
    assert "x-client" not in {k.lower() for k in client_ws.headers}
    assert handler.ws_sessions.active_count() == 0


@pytest.mark.asyncio
async def test_ws_pi_codex_responses_alias_is_stamped():
    """The Pi-compatible Codex alias gets the same client stamp as /v1/responses."""
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
    ]
    connect_calls: list[tuple[tuple, dict]] = []
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream, connect_calls=connect_calls)
    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers={
            "authorization": "Bearer test",
            "user-agent": "pi/0.11.11 (darwin 25.5.0; arm64)",
        },
    )
    client_ws.url = SimpleNamespace(path="/v1/codex/responses")
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert len(connect_calls) == 1
    forwarded_headers = connect_calls[0][1]["additional_headers"]
    assert forwarded_headers["x-client"] == "codex"
    assert handler.ws_sessions.active_count() == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("store", [True, False])
@pytest.mark.parametrize(
    "include",
    [
        pytest.param(None, id="omitted"),
        pytest.param(["response.output_text.done"], id="missing-marker"),
        pytest.param(
            ["response.output_text.done", "reasoning.encrypted_content"],
            id="existing-marker",
        ),
        pytest.param("not-a-list", id="non-list"),
    ],
)
async def test_ws_memory_continuation_replays_history_without_previous_response_id(include, store):
    function_call = {
        "type": "function_call",
        "id": "fc-1",
        "call_id": "call-1",
        "name": "memory_search",
        "arguments": "{}",
    }
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r-1"}}),
        json.dumps({"type": "response.output_item.added", "item": function_call}),
        json.dumps({"type": "response.output_item.done", "item": function_call}),
        json.dumps({"type": "response.completed", "response": {"id": "r-1"}}),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)
    client_ws = _FakeWebSocket(
        frames=[
            json.dumps(
                {
                    "type": "response.create",
                    "response": {
                        "model": "gpt-5.4",
                        "input": "remember this",
                        "store": store,
                    },
                }
            )
        ],
        hold_after_initial=True,
    )
    if include is not None:
        client_ws._frames[0] = json.dumps(
            {
                "type": "response.create",
                "response": {
                    "model": "gpt-5.4",
                    "input": "remember this",
                    "store": store,
                    "include": include,
                },
            }
        )
    client_ws.headers["x-headroom-user-id"] = "user-1"
    handler = _DummyOpenAIHandler()
    handler.memory_handler = _MemoryWsHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert len(upstream.sent) >= 2
    expected_include = (
        ["reasoning.encrypted_content"]
        if include is None
        else (
            include
            if not isinstance(include, list)
            else (
                include
                if "reasoning.encrypted_content" in include
                else [*include, "reasoning.encrypted_content"]
            )
        )
    )
    assert json.loads(upstream.sent[0])["response"]["include"] == expected_include
    continuation = json.loads(upstream.sent[1])
    assert "previous_response_id" not in continuation["response"]
    assert continuation["response"]["model"] == "gpt-5.4"
    assert continuation["response"]["store"] is store
    assert continuation["response"]["include"] == expected_include
    assert continuation["response"]["tools"]
    assert continuation["response"]["instructions"]
    assert continuation["response"]["input"] == [
        {"role": "user", "content": "remember this"},
        function_call,
        {
            "type": "function_call_output",
            "call_id": "call-1",
            "output": '{"memories": []}',
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "initial_frame",
    [
        pytest.param("not-json", id="initial-non-json"),
        pytest.param(
            json.dumps({"type": "response.create", "response": []}),
            id="initial-non-mapping-response",
        ),
    ],
)
async def test_ws_memory_frame_shape_guards_fail_open(initial_frame):
    later_frames = [
        json.dumps(
            {
                "type": "response.create",
                "response": {"model": "gpt-5.4", "input": []},
            }
        ),
        json.dumps({"type": "response.create", "response": "invalid"}),
    ]
    frames = [initial_frame, *later_frames]
    upstream = _FakeUpstream([], hold_after_events=True)
    fake_ws_mod = _make_fake_websockets_module(upstream)
    client_ws = _FakeWebSocket(frames=frames, hold_after_initial=True)
    client_ws.headers["x-headroom-user-id"] = "user-1"
    handler = _DummyOpenAIHandler()
    handler.memory_handler = _MemoryWsHandler()

    async def _trigger_disconnect() -> None:
        await asyncio.sleep(0.05)
        client_ws.trigger_disconnect()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        trigger_task = asyncio.create_task(_trigger_disconnect())
        try:
            await asyncio.wait_for(handler.handle_openai_responses_ws(client_ws), timeout=2.0)
        finally:
            trigger_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await trigger_task

    assert upstream.sent[0] == initial_frame
    forwarded_valid = json.loads(upstream.sent[1])["response"]
    assert forwarded_valid["model"] == "gpt-5.4"
    assert forwarded_valid["input"] == []
    assert forwarded_valid["tools"]
    assert forwarded_valid["include"] == ["reasoning.encrypted_content"]
    assert upstream.sent[2] == later_frames[1]


@pytest.mark.asyncio
async def test_ws_memory_enabled_non_memory_response_streams_completion():
    message_item = {
        "type": "message",
        "id": "message-1",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "hello"}],
    }
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r-1"}}),
        json.dumps({"type": "response.output_item.added", "item": message_item}),
        json.dumps({"type": "response.output_item.done", "item": message_item}),
        json.dumps({"type": "response.completed", "response": {"id": "r-1"}}),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)
    client_ws = _FakeWebSocket(frames=[_first_frame()])
    client_ws.headers["x-headroom-user-id"] = "user-1"
    handler = _DummyOpenAIHandler()
    handler.memory_handler = _MemoryWsHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    forwarded_initial = json.loads(upstream.sent[0])["response"]
    assert forwarded_initial["model"] == "gpt-5.4"
    assert forwarded_initial["input"] == "hi"
    assert forwarded_initial["tools"]
    assert forwarded_initial["include"] == ["reasoning.encrypted_content"]
    assert client_ws.sent_text == upstream_events
    assert len(upstream.sent) == 1


@pytest.mark.asyncio
async def test_ws_memory_context_lookup_exception_fails_open_and_survives_subsequent_traffic():
    import sqlite3

    class _FailingWsContextMemoryHandler(_MemoryWsHandler):
        def __init__(self) -> None:
            super().__init__()
            self.config.inject_context = True
            self.config.inject_tools = False
            self.call_count = 0

        async def search_and_format_context(self, user_id, messages, **kwargs):
            self.call_count += 1
            raise sqlite3.OperationalError("unable to open database file")

    first_frame = json.dumps(
        {
            "type": "response.create",
            "response": {
                "model": "gpt-5.4",
                "input": "turn 1 original",
            },
        }
    )
    second_frame = json.dumps(
        {
            "type": "response.create",
            "response": {
                "model": "gpt-5.4",
                "input": "turn 2 original",
            },
        }
    )
    turn1_events = [
        json.dumps({"type": "response.created", "response": {"id": "r-1"}}),
        json.dumps({"type": "response.completed", "response": {"id": "r-1"}}),
    ]
    turn2_events = [
        json.dumps({"type": "response.created", "response": {"id": "r-2"}}),
        json.dumps({"type": "response.completed", "response": {"id": "r-2"}}),
    ]
    expected_events = turn1_events + turn2_events

    first_sent = asyncio.Event()
    second_sent = asyncio.Event()
    turn1_done = asyncio.Event()
    turn2_done = asyncio.Event()
    both_completed = asyncio.Event()

    class _CoordinatedUpstream(_FakeUpstream):
        async def send(self, payload: str) -> None:
            self.sent.append(payload)
            if len(self.sent) == 1:
                first_sent.set()
            elif len(self.sent) == 2:
                second_sent.set()

        async def _iter(self):
            await first_sent.wait()
            for ev in turn1_events:
                yield ev
            await second_sent.wait()
            for ev in turn2_events:
                yield ev
            await both_completed.wait()

    class _CoordinatedClientWebSocket(_FakeWebSocket):
        async def send_text(self, text: str) -> None:
            await super().send_text(text)
            if '"id": "r-1"' in text and "response.completed" in text:
                turn1_done.set()
            elif '"id": "r-2"' in text and "response.completed" in text:
                turn2_done.set()
                both_completed.set()

        async def receive_text(self) -> str:
            if not first_sent.is_set():
                return first_frame
            await turn1_done.wait()
            if not second_sent.is_set():
                return second_frame
            await turn2_done.wait()
            raise _FakeWebSocketDisconnect("client closed")

    upstream = _CoordinatedUpstream([])
    fake_ws_mod = _make_fake_websockets_module(upstream)
    client_ws = _CoordinatedClientWebSocket([])
    client_ws.headers["x-headroom-user-id"] = "user-1"
    handler = _DummyOpenAIHandler()
    memory_handler = _FailingWsContextMemoryHandler()
    handler.memory_handler = memory_handler

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await asyncio.wait_for(handler.handle_openai_responses_ws(client_ws), timeout=5.0)

    # Both turns must reach upstream without injected memory
    assert len(upstream.sent) == 2
    sent0 = json.loads(upstream.sent[0])["response"]
    sent1 = json.loads(upstream.sent[1])["response"]
    assert sent0["input"] == "turn 1 original"
    assert sent1["input"] == "turn 2 original"

    # Streaming socket connection survived and client received all upstream events
    assert client_ws.sent_text == expected_events
    assert memory_handler.call_count == 2


@pytest.mark.asyncio
async def test_ws_late_memory_call_after_streamed_message_passes_through():
    message_item = {
        "type": "message",
        "id": "message-1",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "searching"}],
    }
    function_call = {
        "type": "function_call",
        "id": "fc-1",
        "call_id": "call-1",
        "name": "memory_search",
        "arguments": "{}",
    }
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r-1"}}),
        json.dumps({"type": "response.output_item.added", "item": message_item}),
        json.dumps({"type": "response.output_item.done", "item": message_item}),
        json.dumps({"type": "response.output_item.added", "item": function_call}),
        json.dumps({"type": "response.output_item.done", "item": function_call}),
        json.dumps({"type": "response.completed", "response": {"id": "r-1"}}),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)
    client_ws = _FakeWebSocket(frames=[_first_frame()])
    client_ws.headers["x-headroom-user-id"] = "user-1"
    handler = _DummyOpenAIHandler()
    handler.memory_handler = _MemoryWsHandler()
    executed: list[tuple[str, dict, str, str]] = []

    async def _execute_memory_tool(name, args, user_id, provider, *, request_context=None):
        executed.append((name, args, user_id, provider))
        return '{"memories": []}'

    handler.memory_handler._execute_memory_tool = _execute_memory_tool

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert client_ws.sent_text == upstream_events
    assert len(upstream.sent) == 1
    assert executed == []


@pytest.mark.asyncio
@pytest.mark.parametrize("preinitialized", [False, True])
async def test_ws_unresolved_project_memory_tool_skips_backend_initialization(
    tmp_path, monkeypatch, preinitialized
):
    from headroom.memory.storage_router import MemoryStorageMode
    from headroom.proxy.memory_handler import MemoryConfig, MemoryHandler

    function_call = {
        "type": "function_call",
        "id": "fc-1",
        "call_id": "call-1",
        "name": "memory_search",
        "arguments": '{"query": "private memory"}',
    }
    upstream = _FakeUpstream(
        [
            json.dumps({"type": "response.created", "response": {"id": "r-1"}}),
            json.dumps({"type": "response.output_item.added", "item": function_call}),
            json.dumps({"type": "response.output_item.done", "item": function_call}),
            json.dumps({"type": "response.completed", "response": {"id": "r-1"}}),
        ]
    )
    first_frame = json.loads(_first_frame())
    first_frame["response"]["tools"] = [
        {"type": "function", "name": "client_tool", "parameters": {"type": "object"}}
    ]
    client_ws = _FakeWebSocket(
        frames=[json.dumps(first_frame)],
        headers={
            "authorization": "Bearer test",
            "user-agent": "generic-ws-client",
            "x-headroom-user-id": "user-1",
        },
        hold_after_initial=True,
    )
    handler = _DummyOpenAIHandler()
    memory_handler = MemoryHandler(
        MemoryConfig(
            enabled=True,
            inject_context=False,
            inject_tools=True,
            storage_mode=MemoryStorageMode.PROJECT,
            db_path=str(tmp_path / "global.db"),
        )
    )
    handler.memory_handler = memory_handler
    global_backend = object() if preinitialized else None
    memory_handler._backend = global_backend
    memory_handler._initialized = preinitialized
    learner = MagicMock()
    learner._backend = None
    handler.traffic_learner = learner
    initialized = []
    executed = []
    execute_memory_tool = memory_handler._execute_memory_tool

    async def _unexpected_initialization():
        initialized.append(True)
        raise AssertionError("Unresolved project initialized the global memory backend")

    async def _execute_memory_tool(name, args, user_id, provider, *, request_context=None):
        executed.append((name, args, user_id, provider, request_context))
        return await execute_memory_tool(
            name, args, user_id, provider, request_context=request_context
        )

    monkeypatch.setattr(memory_handler, "_ensure_initialized", _unexpected_initialization)
    monkeypatch.setattr(memory_handler, "_execute_memory_tool", _execute_memory_tool)
    monkeypatch.setenv("HEADROOM_MEMORY_INJECTION_MODE", "live_zone_tail")
    with (
        patch.dict(sys.modules, {"websockets": _make_fake_websockets_module(upstream)}),
        patch.object(MemoryHandler, "backend", new_callable=PropertyMock) as backend_access,
    ):
        backend_access.return_value = global_backend
        await asyncio.wait_for(handler.handle_openai_responses_ws(client_ws), timeout=2.0)

    backend_access.assert_not_called()
    learner.set_backend.assert_not_called()
    learner.extract_tool_results_from_messages.assert_not_called()
    assert learner._backend is None
    assert initialized == []
    assert memory_handler._backend is global_backend
    assert not (tmp_path / "global.db").exists()
    assert len(executed) == 1
    name, args, user_id, provider, request_context = executed[0]
    assert (name, args, user_id, provider) == (
        "memory_search",
        {"query": "private memory"},
        "user-1",
        "openai",
    )
    assert memory_handler.is_project_unresolved(request_context)
    assert request_context.project_root_override is None
    assert len(upstream.sent) == 2
    assert "memory_search" in [
        tool["name"] for tool in json.loads(upstream.sent[0])["response"]["tools"]
    ]
    continuation = json.loads(upstream.sent[1])["response"]
    assert continuation["input"][-2] == function_call
    assert continuation["input"][-1]["call_id"] == "call-1"
    assert json.loads(continuation["input"][-1]["output"]) == {
        "status": "skipped",
        "reason": "project_unresolved",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("change_at", ["before-completion", "during-initialization"])
async def test_ws_workspace_and_user_change_discards_stale_memory_response(
    tmp_path, monkeypatch, change_at
):
    from headroom.memory.storage_router import MemoryStorageMode
    from headroom.proxy.memory_handler import MemoryConfig, MemoryHandler

    function_call = {
        "type": "function_call",
        "id": "fc-1",
        "call_id": "call-1",
        "name": "memory_search",
        "arguments": "{}",
    }
    events = [
        json.dumps({"type": "response.created", "response": {"id": "r-1"}}),
        json.dumps({"type": "response.output_item.added", "item": function_call}),
        json.dumps({"type": "response.output_item.done", "item": function_call}),
        json.dumps({"type": "response.completed", "response": {"id": "r-1"}}),
    ]
    workspaces = [tmp_path / "workspace-one", tmp_path / "workspace-two"]
    for workspace in workspaces:
        workspace.mkdir()
    frames = [
        json.dumps(
            {
                "type": "response.create",
                "response": {
                    "model": "gpt-5.4",
                    "input": workspace.name,
                    "instructions": f"Working directory: {workspace}",
                    "tools": [
                        {
                            "type": "function",
                            "name": "client_tool",
                            "parameters": {"type": "object"},
                        }
                    ],
                },
            }
        )
        for workspace in workspaces
    ]
    client_ws = _FakeWebSocket(
        frames=[frames[0]],
        headers={
            "authorization": "Bearer test",
            "user-agent": "generic-ws-client",
            "x-headroom-user-id": "user-1",
        },
        hold_after_initial=True,
    )
    upstream = _FakeUpstream([])
    handler = _DummyOpenAIHandler()
    memory_handler = MemoryHandler(
        MemoryConfig(
            enabled=True,
            inject_context=False,
            inject_tools=True,
            storage_mode=MemoryStorageMode.PROJECT,
            db_path=str(tmp_path / "global.db"),
        )
    )
    handler.memory_handler = memory_handler
    change_ready = asyncio.Event()
    changed_frame_sent = asyncio.Event()
    initialized = []
    executed = []
    identities = []
    resolve_identity = openai_module.resolve_memory_identity
    receive_text = client_ws.receive_text
    send = upstream.send
    execute_memory_tool = memory_handler._execute_memory_tool

    def _resolve_identity(websocket):
        user_id = resolve_identity(websocket)
        identities.append(user_id)
        return user_id

    async def _receive_text():
        if client_ws._frames:
            return await receive_text()
        await change_ready.wait()
        client_ws.headers["x-headroom-user-id"] = "user-2"
        monkeypatch.setattr(client_ws, "receive_text", receive_text)
        return frames[1]

    async def _send(payload):
        await send(payload)
        if json.loads(payload)["response"]["input"] == workspaces[1].name:
            changed_frame_sent.set()

    async def _iter():
        for event in events[:-1]:
            yield event
        if change_at == "before-completion":
            change_ready.set()
            await changed_frame_sent.wait()
        yield events[-1]

    async def _ensure_initialized():
        initialized.append(True)
        change_ready.set()
        await changed_frame_sent.wait()

    async def _execute_memory_tool(name, args, user_id, provider, *, request_context=None):
        executed.append((name, args, user_id, provider, request_context))
        return await execute_memory_tool(
            name, args, user_id, provider, request_context=request_context
        )

    monkeypatch.setattr(openai_module, "resolve_memory_identity", _resolve_identity)
    monkeypatch.setattr(client_ws, "receive_text", _receive_text)
    monkeypatch.setattr(upstream, "send", _send)
    monkeypatch.setattr(upstream, "_iter", _iter)
    monkeypatch.setattr(memory_handler, "_ensure_initialized", _ensure_initialized)
    monkeypatch.setattr(memory_handler, "_execute_memory_tool", _execute_memory_tool)
    monkeypatch.setenv("HEADROOM_MEMORY_INJECTION_MODE", "live_zone_tail")
    with patch.dict(sys.modules, {"websockets": _make_fake_websockets_module(upstream)}):
        await asyncio.wait_for(handler.handle_openai_responses_ws(client_ws), timeout=2.0)

    assert changed_frame_sent.is_set()
    assert identities == ["user-1", "user-2"]
    assert initialized == ([True] if change_at == "during-initialization" else [])
    assert executed == []
    assert len(upstream.sent) == 2
    assert [json.loads(frame)["response"]["input"] for frame in upstream.sent] == [
        workspace.name for workspace in workspaces
    ]
    assert json.loads(upstream.sent[1])["response"]["instructions"].startswith(
        f"Working directory: {workspaces[1]}"
    )
    assert client_ws.sent_text == events


@pytest.mark.asyncio
async def test_ws_memory_continuation_handles_invalid_item_arguments_and_unavailable_backend():
    function_call = {
        "type": "function_call",
        "id": "fc-1",
        "call_id": "call-1",
        "name": "memory_search",
        "arguments": "{malformed",
    }
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r-1"}}),
        json.dumps({"type": "response.output_item.done", "item": "invalid"}),
        json.dumps({"type": "response.output_item.added", "item": function_call}),
        json.dumps({"type": "response.output_item.done", "item": function_call}),
        json.dumps({"type": "response.completed", "response": {"id": "r-1"}}),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)
    client_ws = _FakeWebSocket(frames=[_first_frame()])
    client_ws.headers["x-headroom-user-id"] = "user-1"
    handler = _DummyOpenAIHandler()
    handler.memory_handler = _MemoryWsHandler()

    async def _leave_backend_unavailable():
        return None

    handler.memory_handler._ensure_initialized = _leave_backend_unavailable

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert len(upstream.sent) == 2
    continuation = json.loads(upstream.sent[1])["response"]
    assert continuation["input"] == [
        {"role": "user", "content": "hi"},
        function_call,
        {
            "type": "function_call_output",
            "call_id": "call-1",
            "output": '{"error": "backend not ready"}',
        },
    ]
    assert continuation["input"][-1] == {
        "type": "function_call_output",
        "call_id": "call-1",
        "output": '{"error": "backend not ready"}',
    }


@pytest.mark.asyncio
async def test_ws_memory_continuation_normalizes_malformed_arguments():
    function_call = {
        "type": "function_call",
        "id": "fc-1",
        "call_id": "call-1",
        "name": "memory_search",
        "arguments": "{malformed",
    }
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r-1"}}),
        json.dumps({"type": "response.output_item.done", "item": "invalid"}),
        json.dumps({"type": "response.output_item.added", "item": function_call}),
        json.dumps({"type": "response.output_item.done", "item": function_call}),
        json.dumps({"type": "response.completed", "response": {"id": "r-1"}}),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)
    client_ws = _FakeWebSocket(frames=[_first_frame()])
    client_ws.headers["x-headroom-user-id"] = "user-1"
    handler = _DummyOpenAIHandler()
    handler.memory_handler = _MemoryWsHandler()
    executed: list[tuple[str, dict, str, str]] = []

    async def _execute_memory_tool(name, args, user_id, provider, *, request_context=None):
        executed.append((name, args, user_id, provider))
        return '{"memories": []}'

    handler.memory_handler._execute_memory_tool = _execute_memory_tool

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert executed == [("memory_search", {}, "user-1", "openai")]


@pytest.mark.asyncio
async def test_ws_memory_tools_preserve_explicit_store_false_while_injecting():
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r-1"}}),
        json.dumps({"type": "response.completed", "response": {"id": "r-1"}}),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)
    client_ws = _FakeWebSocket(
        frames=[
            json.dumps(
                {
                    "type": "response.create",
                    "response": {
                        "model": "gpt-5.4",
                        "input": "use stateless memory",
                        "store": False,
                    },
                }
            )
        ],
        hold_after_initial=True,
    )
    client_ws.headers["x-headroom-user-id"] = "user-1"
    handler = _DummyOpenAIHandler()
    handler.memory_handler = _MemoryWsHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert len(upstream.sent) == 1
    initial = json.loads(upstream.sent[0])["response"]
    assert initial["store"] is False
    assert [tool["name"] for tool in initial["tools"]] == ["memory_search"]
    assert initial["include"] == ["reasoning.encrypted_content"]


@pytest.mark.asyncio
async def test_ws_memory_continuation_continues_pre_stream_and_passes_late_call():
    function_call_one = {
        "type": "function_call",
        "id": "fc-1",
        "call_id": "call-1",
        "name": "memory_search",
        "arguments": "{}",
    }
    function_call_two = {
        "type": "function_call",
        "id": "fc-2",
        "call_id": "call-2",
        "name": "memory_search",
        "arguments": "{}",
    }
    reasoning_without_encryption = {
        "type": "reasoning",
        "id": "reasoning-1",
        "summary": [],
    }
    reasoning_with_encryption = {
        "type": "reasoning",
        "id": "reasoning-2",
        "summary": [],
        "encrypted_content": "encrypted-2",
    }
    message_item = {
        "type": "message",
        "id": "message-2",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "searching"}],
    }
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r-1"}}),
        json.dumps({"type": "response.output_item.added", "item": reasoning_without_encryption}),
        json.dumps({"type": "response.output_item.done", "item": reasoning_without_encryption}),
        json.dumps({"type": "response.output_item.added", "item": function_call_one}),
        json.dumps({"type": "response.output_item.done", "item": function_call_one}),
        json.dumps({"type": "response.completed", "response": {"id": "r-1"}}),
        json.dumps({"type": "response.created", "response": {"id": "r-2"}}),
        json.dumps({"type": "response.output_item.added", "item": reasoning_with_encryption}),
        json.dumps({"type": "response.output_item.done", "item": reasoning_with_encryption}),
        json.dumps({"type": "response.output_item.added", "item": message_item}),
        json.dumps({"type": "response.output_item.done", "item": message_item}),
        json.dumps({"type": "response.output_item.added", "item": function_call_two}),
        json.dumps({"type": "response.output_item.done", "item": function_call_two}),
        json.dumps({"type": "response.completed", "response": {"id": "r-2"}}),
    ]
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)
    client_ws = _FakeWebSocket(
        frames=[
            json.dumps(
                {
                    "type": "response.create",
                    "response": {
                        "model": "gpt-5.4",
                        "input": "remember this",
                        "client_metadata": {
                            "ws_request_header_x_openai_internal_codex_responses_lite": "true",
                            "keep": "yes",
                        },
                    },
                }
            )
        ],
        hold_after_initial=True,
    )
    client_ws.headers["x-headroom-user-id"] = "user-1"
    handler = _DummyOpenAIHandler()
    handler.memory_handler = _MemoryWsHandler()
    executed: list[tuple[str, dict, str, str]] = []

    async def _execute_memory_tool(name, args, user_id, provider, *, request_context=None):
        executed.append((name, args, user_id, provider))
        return '{"memories": []}'

    handler.memory_handler._execute_memory_tool = _execute_memory_tool

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert len(upstream.sent) == 2
    first_continuation = json.loads(upstream.sent[1])["response"]["input"]
    assert reasoning_without_encryption not in first_continuation
    assert function_call_one in first_continuation
    assert {
        "type": "function_call_output",
        "call_id": "call-1",
        "output": '{"memories": []}',
    } in first_continuation
    assert json.loads(upstream.sent[1])["response"]["client_metadata"] == {"keep": "yes"}

    second_response = [json.loads(frame) for frame in client_ws.sent_text]
    assert [event["type"] for event in second_response] == [
        "response.created",
        "response.output_item.added",
        "response.output_item.done",
        "response.output_item.added",
        "response.output_item.done",
        "response.output_item.added",
        "response.output_item.done",
        "response.completed",
    ]
    assert second_response[0]["response"]["id"] == "r-2"
    assert second_response[2]["item"] == reasoning_with_encryption
    assert second_response[3]["item"] == message_item
    assert second_response[4]["item"] == message_item
    assert second_response[5]["item"] == function_call_two
    assert second_response[6]["item"] == function_call_two
    assert second_response[7]["response"]["id"] == "r-2"
    assert executed == [("memory_search", {}, "user-1", "openai")]


@pytest.mark.asyncio
async def test_ws_session_metrics_track_model_per_response_create():
    """A model switch on one WS session must affect the next request outcome."""
    upstream_events = [
        json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
        json.dumps(
            {
                "type": "response.completed",
                "response": {
                    "id": "r_1",
                    "model": "model-a",
                    "usage": {"input_tokens": 10, "output_tokens": 1},
                },
            }
        ),
        json.dumps({"type": "response.created", "response": {"id": "r_2"}}),
        json.dumps(
            {
                "type": "response.completed",
                "response": {
                    "id": "r_2",
                    "model": "model-b",
                    "usage": {"input_tokens": 10, "output_tokens": 1},
                },
            }
        ),
    ]
    first_frame = json.dumps(
        {
            "type": "response.create",
            "response": {"model": "model-a", "input": "first turn"},
        }
    )
    second_frame = json.dumps(
        {
            "type": "response.create",
            "response": {"model": "model-b", "input": "second turn"},
        }
    )
    upstream = _FakeUpstream(upstream_events)
    fake_ws_mod = _make_fake_websockets_module(upstream)
    client_ws = _FakeWebSocket(frames=[first_frame, second_frame])
    handler = _DummyOpenAIHandler()

    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)

    assert [request["model"] for request in handler.metrics.recorded_requests] == [
        "model-a",
        "model-b",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("usage", "expected"),
    [({"input_tokens": 10, "output_tokens": 1}, [("ws_fold", True)]), (None, [])],
    ids=["billed", "usage_less"],
)
async def test_ws_turn_hook_savings_reach_the_turn_outcome(usage, expected):
    """A turn hook's savings on a Codex WS turn must reach that turn's outcome.

    The WS path compressed without ``savings_tags``, so ``ctx.record_savings``
    wrote into a throwaway dict and ``/stats`` never saw the attribution. A turn
    with no input usage books nothing, the same gate as its headline savings.
    """
    from headroom.proxy.savings_attribution import from_tags
    from headroom.proxy.turn_hooks import clear_turn_hooks, register_turn_hook

    class _DropOldInput:
        name = "drop_old_input"
        savings_source = "ws_fold"
        stream_safe = True

        def on_request(self, ctx: SimpleNamespace) -> None:
            del ctx.messages[:-1]

    first = json.dumps(
        {
            "type": "response.create",
            "response": {
                "model": "gpt-5.4",
                "input": [
                    {"type": "message", "role": "user", "content": "old " * 50},
                    {"type": "message", "role": "user", "content": "new"},
                ],
            },
        }
    )
    upstream = _FakeUpstream(
        [
            json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
            json.dumps(
                {
                    "type": "response.completed",
                    "response": {"id": "r_1", **({"usage": usage} if usage else {})},
                }
            ),
        ]
    )
    client_ws = _FakeWebSocket(frames=[first])
    handler = _DummyOpenAIHandler()
    handler.config.optimize = True
    outcomes = []

    async def _record_request_outcome(outcome):
        outcomes.append(outcome)

    handler._record_request_outcome = _record_request_outcome

    clear_turn_hooks()
    register_turn_hook(_DropOldInput())
    try:
        with patch.dict(sys.modules, {"websockets": _make_fake_websockets_module(upstream)}):
            await handler.handle_openai_responses_ws(client_ws)
    finally:
        clear_turn_hooks()

    sent = json.loads(upstream.sent[0])["response"]["input"]
    assert [item["content"] for item in sent] == ["new"]  # the hook really ran
    rows = [row for outcome in outcomes for row in from_tags(outcome.tags)]
    assert [(row["source"], row["realized"]) for row in rows] == expected
    assert all(row["tokens"] > 0 for row in rows)


class _UpstreamAfterSends(_FakeUpstream):
    """Streams its events only once ``sends`` frames reached it, so every frame's
    savings are pending before the one usage-carrying outcome claims them."""

    def __init__(self, events: list[str], *, sends: int) -> None:
        super().__init__(events)
        self._sends = sends

    async def _iter(self):
        while len(self.sent) < self._sends:
            await asyncio.sleep(0)
        for ev in self._events:
            yield ev


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sources_per_frame", "frames_n", "expected_rows", "overflowed"),
    [
        (lambda i: "tool_search", 33, 2, False),
        (lambda i: f"src{i}", 33, 34, False),
        # ws_fold + 255 named sources fill MAX_NAMED_ROWS; the other 45 share one row.
        (lambda i: f"src{i}", 300, 257, True),
    ],
    ids=["repeated_source", "distinct_sources", "distinct_sources_past_the_bound"],
)
async def test_ws_pending_savings_beyond_32_rows_are_all_booked(
    sources_per_frame, frames_n, expected_rows, overflowed
):
    """Frames whose responses fail hand every token and every event to the
    next completion with usage, the billed turn.

    Rows coalesce to one per (source, realized, estimated) key; distinct
    sources past ``MAX_NAMED_ROWS`` fold into ``other`` rather than growing
    the session's pending list without bound.
    """
    from headroom.proxy.prometheus_metrics import PrometheusMetrics
    from headroom.proxy.savings_attribution import SAVINGS_ATTRIBUTION_TAG, from_tags
    from headroom.proxy.turn_hooks import clear_turn_hooks, register_turn_hook

    seen = {"frame": 0}

    class _DeferTools:
        name = "defer_tools"
        savings_source = "ws_fold"
        stream_safe = True

        def on_request(self, ctx: SimpleNamespace) -> None:
            del ctx.messages[:-1]
            ctx.record_savings(sources_per_frame(seen["frame"]), tokens=100, usd=0.01)
            seen["frame"] += 1

    def _frame(i: int) -> str:
        return json.dumps(
            {
                "type": "response.create",
                "response": {
                    "model": "gpt-5.4",
                    "input": [
                        {"type": "message", "role": "user", "content": f"old {i} " * 50},
                        {"type": "message", "role": "user", "content": f"new {i}"},
                    ],
                },
            }
        )

    failed = [
        json.dumps({"type": kind, "response": {"id": f"r_{i}"}})
        for i in range(frames_n - 1)
        for kind in ("response.created", "response.failed")
    ]
    upstream = _UpstreamAfterSends(
        [
            *failed,
            json.dumps({"type": "response.created", "response": {"id": "r_last"}}),
            json.dumps(
                {
                    "type": "response.completed",
                    "response": {
                        "id": "r_last",
                        "usage": {"input_tokens": 10, "output_tokens": 1},
                    },
                }
            ),
        ],
        sends=frames_n,
    )
    client_ws = _FakeWebSocket(frames=[_frame(i) for i in range(frames_n)])
    handler = _DummyOpenAIHandler()
    handler.config.optimize = True
    outcomes = []

    async def _record_request_outcome(outcome):
        outcomes.append(outcome)

    handler._record_request_outcome = _record_request_outcome

    clear_turn_hooks()
    register_turn_hook(_DeferTools())
    try:
        with patch.dict(sys.modules, {"websockets": _make_fake_websockets_module(upstream)}):
            await handler.handle_openai_responses_ws(client_ws)
    finally:
        clear_turn_hooks()

    assert len(upstream.sent) == frames_n
    assert seen["frame"] == frames_n
    metrics = PrometheusMetrics()
    stored = []
    for outcome in outcomes:
        rows = from_tags(outcome.tags)
        stored.append(len(outcome.tags.get(SAVINGS_ATTRIBUTION_TAG, [])))
        await metrics.record_request(
            provider="openai",
            model="gpt-5.4",
            input_tokens=10,
            output_tokens=1,
            tokens_saved=0,
            latency_ms=1.0,
            savings_attribution=rows,
        )
    hook_rows = [row for row in metrics.savings_by_source.values() if row["source"] != "ws_fold"]
    assert sum(int(row["tokens"]) for row in hook_rows) == 100 * frames_n
    assert sum(int(row["events"]) for row in hook_rows) == frames_n
    assert math.isclose(sum(float(row["usd"]) for row in hook_rows), 0.01 * frames_n)
    assert ("other" in {row["source"] for row in hook_rows}) is overflowed
    assert stored == [expected_rows]


# ---------------------------------------------------------------------------
# Per-turn savings accounting on multi-turn WS sessions
# ---------------------------------------------------------------------------


def _completed(response_id: str, usage: dict | None, event_type: str = "response.completed") -> str:
    response: dict = {"id": response_id}
    if usage is not None:
        response["usage"] = usage
    return json.dumps({"type": event_type, "response": response})


_TERMINAL_MARKERS = (
    '"response.completed"',
    '"response.failed"',
    '"response.incomplete"',
    '"type": "error"',
)
# A create upstream rejects before any response starts: no response events.
_REJECTED = [json.dumps({"type": "error", "error": {"code": "previous_response_not_found"}})]


def _turn_events(index: int, usage: dict | None, terminal: str) -> list[str]:
    if terminal == "error":
        return _REJECTED
    return [
        json.dumps({"type": "response.created", "response": {"id": f"r_{index}"}}),
        _completed(f"r_{index}", usage, terminal),
    ]


class _ScriptedUpstream(_FakeUpstream):
    """Streams each ``(frames_sent, events)`` step of ``script`` only after the
    handler sent that many frames upstream."""

    def __init__(self, script: list[tuple[int, list[str]]]) -> None:
        super().__init__([], hold_after_events=True)
        self._script = script

    async def _iter(self):
        for sent_needed, events in self._script:
            while len(self.sent) < sent_needed:
                await asyncio.sleep(0.002)
            for event in events:
                yield event
        await asyncio.Event().wait()


class _TurnGatedClient(_FakeWebSocket):
    """Sends frame N only after turn N-1's terminal event reached it,
    then disconnects once every turn has ended. With ``overlap`` it sends
    every frame at once, before any response ends.

    The handler books a turn's outcome before relaying its
    ``response.completed``, so each frame lands in the next turn.
    """

    def __init__(self, frames: list[str], *, overlap: bool = False) -> None:
        super().__init__()
        self._turn_frames = list(frames)
        self._turn_count = len(frames)
        self._next = 0
        self._overlap = overlap

    def _completed_seen(self) -> int:
        return sum(1 for text in self.sent_text if any(m in text for m in _TERMINAL_MARKERS))

    async def receive_text(self) -> str:
        if self._next < self._turn_count:
            while not self._overlap and self._completed_seen() < self._next:
                await asyncio.sleep(0.002)
            frame = self._turn_frames[self._next]
            self._next += 1
            return frame
        while self._completed_seen() < self._turn_count:
            await asyncio.sleep(0.002)
        raise _FakeWebSocketDisconnect("client closed")


async def _run_gated_ws_session(
    monkeypatch,
    turns,
    *,
    terminal_types=None,
    frames=None,
    overlap=False,
    script=None,
    memory=False,
):
    """Drive one WS session; ``turns`` is a list of
    ``(usage | None, transforms, tool_saved_tokens)``, one per frame.
    ``terminal_types`` overrides each turn's ``response.completed``
    (``"error"`` rejects the create before any response starts);
    ``frames`` overrides the client's frames (default: ``_first_frame()``);
    ``overlap`` sends every frame before the first response ends;
    ``script`` overrides the upstream events (see ``_ScriptedUpstream``);
    ``memory`` enables transparent memory tools for the session.

    The compression stub reports each turn's hook tool saving on the
    ``turn_hook_tools_saved_tokens`` tag, as a turn hook does.
    """
    monkeypatch.setenv("HEADROOM_OUTPUT_SHAPER", "0")
    monkeypatch.setattr(openai_module, "COMPRESSION_TIMEOUT_SECONDS", 30.0)
    upstream = _ScriptedUpstream(
        script
        or [
            (
                len(turns) if overlap else i,
                _turn_events(i, usage, (terminal_types or {}).get(i - 1, "response.completed")),
            )
            for i, (usage, _t, _s) in enumerate(turns, start=1)
        ]
    )
    client_ws = _TurnGatedClient(frames or [_first_frame() for _ in turns], overlap=overlap)
    handler = _DummyOpenAIHandler()
    if memory:
        client_ws.headers["x-headroom-user-id"] = "user-1"
        handler.memory_handler = _MemoryWsHandler()
    handler.config.optimize = True
    calls = 0

    def _compress(payload, *, model, request_id, savings_tags=None, **_kwargs):
        nonlocal calls
        _usage, transforms, tool_saved = turns[calls]
        calls += 1
        if savings_tags is not None and tool_saved:
            savings_tags["turn_hook_tools_saved_tokens"] = tool_saved
        inner = {"model": "gpt-5.4", "input": f"compressed-{calls}"}
        return inner, True, 5, list(transforms), "compressed", 10, 5, 10

    handler._compress_openai_responses_payload = _compress  # type: ignore[method-assign]
    outcomes = []

    async def _record_request_outcome(outcome):
        outcomes.append(outcome)

    handler._record_request_outcome = _record_request_outcome
    with patch.dict(sys.modules, {"websockets": _make_fake_websockets_module(upstream)}):
        await asyncio.wait_for(handler.handle_openai_responses_ws(client_ws), timeout=5.0)
    return outcomes


_USAGE = {"input_tokens": 100, "output_tokens": 10}


@pytest.mark.asyncio
async def test_ws_turn_outcome_carries_its_frames_tool_schema_savings(monkeypatch):
    from headroom.proxy.tool_schema_savings_policy import tool_schema_saved_from_tags

    outcomes = await _run_gated_ws_session(
        monkeypatch,
        [(_USAGE, ["text"], 261), (_USAGE, ["text"], 40)],
    )

    turn_outcomes = [o for o in outcomes if o.provider_input_tokens > 0]
    assert [tool_schema_saved_from_tags(o.tags) for o in turn_outcomes] == [261, 40]
    assert sum(tool_schema_saved_from_tags(o.tags) for o in outcomes) == 301


@pytest.mark.asyncio
async def test_ws_shaper_label_is_booked_only_on_its_own_turn(monkeypatch):
    outcomes = await _run_gated_ws_session(
        monkeypatch,
        [(_USAGE, ["output_shaper:verbosity:L2"], 0), (_USAGE, ["text"], 0)],
    )

    turn_outcomes = [o for o in outcomes if o.provider_input_tokens > 0]
    assert len(turn_outcomes) == 2
    assert "output_shaper:verbosity:L2" in turn_outcomes[0].transforms_applied
    assert "output_shaper:verbosity:L2" not in turn_outcomes[1].transforms_applied
    labelled = [o for o in outcomes if "output_shaper:verbosity:L2" in o.transforms_applied]
    assert len(labelled) == 1


@pytest.mark.asyncio
async def test_ws_usage_less_turn_keeps_tool_savings_pending_and_drops_its_labels(monkeypatch):
    """A usage-less turn's input savings wait for the next usage-carrying turn;
    its shaping labels do not, since the next turn's output is not the one they
    describe and the ledger reads the first stratum label it finds."""
    from headroom.proxy.tool_schema_savings_policy import tool_schema_saved_from_tags

    outcomes = await _run_gated_ws_session(
        monkeypatch,
        [(None, ["output_shaper:verbosity:L2"], 261), (_USAGE, ["text"], 40)],
    )

    usage_outcomes = [o for o in outcomes if o.provider_input_tokens > 0]
    assert len(usage_outcomes) == 1
    assert tool_schema_saved_from_tags(usage_outcomes[0].tags) == 301
    assert "text" in usage_outcomes[0].transforms_applied
    assert "output_shaper:verbosity:L2" not in usage_outcomes[0].transforms_applied
    for outcome in outcomes:
        if outcome.provider_input_tokens <= 0:
            assert tool_schema_saved_from_tags(outcome.tags) == 0
            assert "output_shaper:verbosity:L2" not in outcome.transforms_applied


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", ["response.failed", "response.incomplete"])
async def test_ws_failed_turn_labels_do_not_reach_the_next_turn(monkeypatch, terminal):
    outcomes = await _run_gated_ws_session(
        monkeypatch,
        [(_USAGE, ["output_shaper:verbosity:L2"], 0), (_USAGE, ["text"], 0)],
        terminal_types={0: terminal},
    )

    assert outcomes
    assert all("output_shaper:verbosity:L2" not in o.transforms_applied for o in outcomes)


async def _run_memory_continuation_session(monkeypatch, labels, usages):
    """Drive one client turn that Headroom answers with memory continuations.

    Every usage but the last belongs to a completion that calls a memory tool,
    so Headroom runs the tool and sends the next continuation itself; the last
    is the answer the client sees. ``labels`` are the turn's shaping labels.
    """
    monkeypatch.setenv("HEADROOM_OUTPUT_SHAPER", "0")
    monkeypatch.setattr(openai_module, "COMPRESSION_TIMEOUT_SECONDS", 30.0)
    events = []
    for i, usage in enumerate(usages, start=1):
        events.append(json.dumps({"type": "response.created", "response": {"id": f"r-{i}"}}))
        if i < len(usages):
            function_call = {
                "type": "function_call",
                "id": f"fc-{i}",
                "call_id": f"call-{i}",
                "name": "memory_search",
                "arguments": "{}",
            }
            events.append(json.dumps({"type": "response.output_item.added", "item": function_call}))
            events.append(json.dumps({"type": "response.output_item.done", "item": function_call}))
        events.append(_completed(f"r-{i}", usage))
    upstream = _FakeUpstream(events)
    client_ws = _FakeWebSocket(frames=[_first_frame()], hold_after_initial=True)
    client_ws.headers["x-headroom-user-id"] = "user-1"
    handler = _DummyOpenAIHandler()
    handler.config.optimize = True
    handler.memory_handler = _MemoryWsHandler()

    def _compress(payload, *, model, request_id, **_kwargs):
        shaped = {**payload, "instructions": "shaped"}
        return shaped, True, 5, list(labels), "compressed", 10, 5, 10

    handler._compress_openai_responses_payload = _compress  # type: ignore[method-assign]
    outcomes = []

    async def _record_request_outcome(outcome):
        outcomes.append(outcome)

    handler._record_request_outcome = _record_request_outcome
    with patch.dict(sys.modules, {"websockets": _make_fake_websockets_module(upstream)}):
        await asyncio.wait_for(handler.handle_openai_responses_ws(client_ws), timeout=5.0)
    assert len(upstream.sent) == len(usages), "expected Headroom to send each continuation"
    return outcomes


@pytest.mark.asyncio
async def test_ws_memory_continuation_outcome_keeps_the_turn_labels(monkeypatch):
    outcomes = await _run_memory_continuation_session(
        monkeypatch,
        ["text", "output_shaper:verbosity:L2"],
        [_USAGE, {"input_tokens": 150, "output_tokens": 20}],
    )

    turn_outcomes = [o for o in outcomes if o.provider_input_tokens > 0]
    assert [o.provider_input_tokens for o in turn_outcomes] == [100, 150]
    assert all("text" in o.transforms_applied for o in turn_outcomes)
    # One logical turn is one output-savings observation: the hidden memory
    # completion is billed and keeps its other labels, but only the final
    # completion carries the shaping label (and the turn's whole output).
    hidden, final = turn_outcomes
    assert "output_shaper:verbosity:L2" not in hidden.transforms_applied
    assert "output_shaper:verbosity:L2" in final.transforms_applied
    assert [o.output_tokens for o in turn_outcomes] == [10, 20]
    assert final.shaped_output_tokens == 30


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hidden_outputs, final_output",
    [([30], 120), ([10, 20], 120)],
    ids=["one-continuation", "chained-continuations"],
)
async def test_ws_memory_continuation_is_one_ledger_observation(
    monkeypatch, tmp_path, hidden_outputs, final_output
):
    """A memory continuation is one logical turn billed as several requests:
    the recorder sees one sample of the summed output, not one per request,
    each of which would be credited against the full baseline."""
    from headroom.proxy import output_savings
    from headroom.proxy.outcome import emit_request_outcome
    from headroom.proxy.output_savings import SavingsRecorder, stratum_key, stratum_label

    key = stratum_key(turn_kind="code", input_tokens=8000, model="gpt-5.4", has_tools=True)
    recorder = SavingsRecorder(str(tmp_path / "o.json"), flush_every=1)
    for _ in range(5):
        recorder._ledger.baseline.observe(key, 200)
    monkeypatch.setattr(output_savings, "_RECORDER", recorder)
    monkeypatch.setattr(output_savings, "MODELLED_REDUCTION", {})

    usages = [
        {"input_tokens": 100, "output_tokens": out} for out in [*hidden_outputs, final_output]
    ]
    outcomes = await _run_memory_continuation_session(
        monkeypatch,
        [stratum_label("treatment", key), "output_shaper:verbosity:L2"],
        usages,
    )
    funnel = SimpleNamespace(metrics=MagicMock(), cost_tracker=None, logger=None)
    funnel.metrics.record_request = AsyncMock()
    for outcome in outcomes:
        await emit_request_outcome(funnel, outcome)

    sample = recorder._ledger.treatment[key]
    assert (sample.n, sample.sum) == (1, 150)
    credited = sum(
        call.kwargs["output_tokens_saved"] for call in funnel.metrics.record_request.call_args_list
    )
    assert credited == 50
    # Billing still sees every upstream request's own output and input.
    billed = [c.kwargs for c in funnel.metrics.record_request.call_args_list]
    assert sum(b["output_tokens"] for b in billed) == 150


@pytest.mark.asyncio
@pytest.mark.parametrize("optimize", [False, True])
async def test_ws_extension_steered_turn_label_does_not_reach_any_turn(monkeypatch, optimize):
    """Two turns on one session: the first carries a level-1 steering block an
    extension placed in its input, the second carries none. WebSocket outcomes
    reuse one session label list, so a level credited from turn one's input
    would be booked on turn two as well. Neither outcome may carry it."""
    from headroom.proxy.output_verbosity_policy import steering_text

    monkeypatch.setenv("HEADROOM_OUTPUT_SHAPER", "1")
    monkeypatch.setenv("HEADROOM_VERBOSITY_LEVEL", "2")
    monkeypatch.delenv("HEADROOM_OUTPUT_HOLDOUT", raising=False)
    steered = json.dumps(
        {
            "type": "response.create",
            "response": {"model": "gpt-5.4", "input": f"fix it\n\n{steering_text(1)}"},
        }
    )
    plain = json.dumps(
        {"type": "response.create", "response": {"model": "gpt-5.4", "input": "now test"}}
    )
    usage = {"input_tokens": 10, "output_tokens": 1}
    upstream = _FakeUpstream(
        [
            json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
            json.dumps({"type": "response.completed", "response": {"id": "r_1", "usage": usage}}),
            json.dumps({"type": "response.created", "response": {"id": "r_2"}}),
            json.dumps({"type": "response.completed", "response": {"id": "r_2", "usage": usage}}),
        ]
    )
    handler = _DummyOpenAIHandler()
    handler.config.optimize = optimize
    outcomes = []

    async def _record_request_outcome(outcome):
        outcomes.append(outcome)

    handler._record_request_outcome = _record_request_outcome

    with patch.dict(sys.modules, {"websockets": _make_fake_websockets_module(upstream)}):
        await handler.handle_openai_responses_ws(_FakeWebSocket(frames=[steered, plain]))

    # One outcome per turn: both turns are checked, not just the first.
    assert len([o for o in outcomes if o.provider_input_tokens > 0]) == 2
    for outcome in outcomes:
        assert "output_shaper:verbosity:L1" not in outcome.transforms_applied


async def _run_override_ws(headers, *, query="", connect_error=None, events=(), attempts=None):
    """Drive the WS handler once; return (client, dial calls)."""
    calls: list[tuple[tuple, dict]] = []
    upstream = None if connect_error else _FakeUpstream(list(events))
    fake_ws_mod = _make_fake_websockets_module(
        upstream, connect_calls=calls, connect_error=connect_error
    )
    client_ws = _FakeWebSocket(frames=[_first_frame()], headers=headers)
    client_ws.url = SimpleNamespace(path="/v1/responses", query=query)
    handler = _DummyOpenAIHandler()
    if attempts is not None:
        handler.config.retry_max_attempts = attempts

    async def _fallback(*args, **kwargs):
        return (0, 0, 0, 0, 0, True)

    handler._ws_http_fallback = _fallback  # type: ignore[assignment]
    with patch.dict(sys.modules, {"websockets": fake_ws_mod}):
        await handler.handle_openai_responses_ws(client_ws)
    return client_ws, calls


@pytest.mark.asyncio
async def test_ws_override_naming_the_openai_origin_keeps_env_key_fallback(monkeypatch):
    _patch_public_dns(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    _, calls = await _run_override_ws({"x-headroom-base-url": "https://api.openai.com"})

    assert calls[0][1]["additional_headers"]["Authorization"] == "Bearer sk-env"


@pytest.mark.asyncio
async def test_ws_chatgpt_auth_ignores_unused_base_url_override(monkeypatch):
    monkeypatch.setenv("HEADROOM_ALLOWED_BASE_URLS", "")
    client_ws, calls = await _run_override_ws(
        {
            "authorization": "Bearer chatgpt-session",
            "chatgpt-account-id": "acct-test",
            "x-headroom-base-url": "http://192.168.1.5:4000/v1",
        }
    )

    assert client_ws.close_reason != "unsafe upstream base URL"
    assert calls[0][0][0].startswith("wss://chatgpt.com/")


@pytest.mark.asyncio
async def test_ws_pinned_retries_of_one_address_back_off(monkeypatch):
    _patch_public_dns(monkeypatch)
    backoffs: list[int] = []

    def _delay(base_ms, max_ms, attempt):
        backoffs.append(attempt)
        return 1

    monkeypatch.setattr(openai_module, "jitter_delay_ms", _delay)
    _, calls = await _run_override_ws(
        {"authorization": "Bearer st-test", "x-headroom-base-url": "https://opencode.ai"},
        connect_error=RuntimeError("429"),
        attempts=3,
    )

    assert len(calls) == 3
    assert backoffs == [0, 1]


@pytest.mark.asyncio
async def test_ws_without_override_does_not_forward_client_query():
    _, calls = await _run_override_ws({"authorization": "Bearer sk-test"}, query="foo=1")

    assert "foo=1" not in calls[0][0][0]


@pytest.mark.asyncio
async def test_ws_forwarded_user_agent_is_not_duplicated(monkeypatch):
    _patch_public_dns(monkeypatch)
    _, calls = await _run_override_ws(
        {
            "authorization": "Bearer st-test",
            "user-agent": "client/1",
            "x-headroom-base-url": "https://opencode.ai",
        }
    )

    assert calls[0][1]["user_agent_header"] is None
