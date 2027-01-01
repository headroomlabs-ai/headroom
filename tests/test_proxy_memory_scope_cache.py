"""A3-3 / A3-4: memory scope must isolate response cache and prefix replay.

With ``--memory`` and token-mode context injection, the forwarded request and
answer depend on the caller's memory scope (user + resolved project store).
The response-cache partition, the prefix-tracker lineage, and the recorded
replay snapshot must all stay inside that scope.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

pytest.importorskip("fastapi")

from headroom.proxy.semantic_cache_key_policy import compute_cache_partition
from headroom.proxy.server import ProxyConfig, create_app

_MEMORY_RE = re.compile(r"PRIVATE_MEMORY_[A-Za-z0-9_]+")


@dataclass
class _StubMemory:
    id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class _StubResult:
    memory: _StubMemory
    score: float = 0.95
    related_entities: list[str] = field(default_factory=list)


class _ScopeBackend:
    """Memory backend whose only entry names the scope it was resolved for."""

    def __init__(self, label: str) -> None:
        self.label = label

    async def search_memories(
        self,
        query: str,  # noqa: ARG002
        user_id: str,  # noqa: ARG002
        top_k: int = 10,  # noqa: ARG002
        include_related: bool = False,  # noqa: ARG002
        entities: list[str] | None = None,  # noqa: ARG002
    ) -> list[_StubResult]:
        marker = f"PRIVATE_MEMORY_{self.label}"
        return [
            _StubResult(memory=_StubMemory(id=f"mem_{self.label}", content=marker, metadata={}))
        ]


def _scope_label(user: str, project: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", f"{user}_{project}")


def _memory_marker(user: str, project: str) -> str:
    return f"PRIVATE_MEMORY_{_scope_label(user, project)}"


def _install_memory_stub(proxy: Any) -> None:
    handler = proxy.memory_handler
    assert handler is not None
    handler._backend = _ScopeBackend("unused")
    handler._initialized = True
    router = handler._router
    assert router is not None

    def _backend_for(ctx: Any) -> Any:
        headers = {str(k).lower(): str(v) for k, v in (ctx.headers or {}).items()}
        project = headers.get("x-headroom-project-id") or "none"
        label = _scope_label(ctx.base_user_id or "anon", project)
        return _ScopeBackend(label), router.scope_for(ctx)

    router.backend_for = _backend_for


_PROACTIVE_EXPANSION_TEXT = (
    "<headroom_proactive_expansion>\nrecalled tool output\n</headroom_proactive_expansion>"
)


class _StubCCRTracker:
    """Minimal tracker that always recommends one proactive expansion."""

    def analyze_query(
        self,
        query: str,
        current_turn: int | None = None,
        *,
        workspace_key: str,
        present_hashes: Any = None,
    ) -> list[object]:
        return [object()]

    def execute_expansions(self, recommendations: list[object]) -> list[dict[str, Any]]:
        return [{"hash": "h1", "content": "recalled tool output"}]

    def format_expansions_for_context(
        self,
        expansions: list[dict[str, Any]],
        *,
        workspace_label: str | None = None,
    ) -> str:
        return _PROACTIVE_EXPANSION_TEXT


def _install_proactive_expansion_stub(proxy: Any) -> None:
    proxy.ccr_context_tracker = _StubCCRTracker()
    proxy.config.ccr_proactive_expansion = True
    # The handler resolves the CCR workspace key only when a CCR output
    # injection feature is enabled, even though proactive expansion is gated
    # independently.
    proxy.config.ccr_inject_system_instructions = True


def _config(
    tmp_path: Any,
    *,
    mode: str = "token",
    cache_enabled: bool = True,
    optimize: bool = False,
) -> ProxyConfig:
    return ProxyConfig(
        optimize=optimize,
        disable_kompress=True,
        mode=mode,
        cache_enabled=cache_enabled,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        ccr_inject_tool=False,
        ccr_handle_responses=False,
        ccr_context_tracking=False,
        image_optimize=False,
        memory_enabled=True,
        memory_db_path=str(tmp_path / "memory.db"),
        memory_storage_mode="project",
        memory_inject_context=True,
        memory_inject_tools=False,
        discover_pipeline_extensions=False,
        compression_max_workers=1,
        anthropic_api_url="https://anthropic.invalid",
        openai_api_url="https://openai.invalid",
    )


def _headers(path: str, user: str, project: str) -> dict[str, str]:
    if path == "/v1/messages":
        return {
            "x-api-key": "shared-key",
            "anthropic-version": "2023-06-01",
            "x-headroom-user-id": user,
            "x-headroom-project-id": project,
        }
    return {
        "authorization": "Bearer shared-key",
        "x-headroom-user-id": user,
        "x-headroom-project-id": project,
    }


def _anthropic_reply(text: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 20,
                "output_tokens": 2,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
            },
        },
    )


def _anthropic_cache_write_reply(text: str, cache_write_tokens: int) -> httpx.Response:
    reply = _anthropic_reply(text)
    payload = reply.json()
    payload["usage"]["cache_creation_input_tokens"] = cache_write_tokens
    return httpx.Response(200, json=payload)


def _openai_reply(text: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl_1",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 2, "total_tokens": 22},
        },
    )


ANTHROPIC_BODY = {
    "model": "claude-haiku-4-5",
    "max_tokens": 64,
    "messages": [{"role": "user", "content": "What is my secret?"}],
    "stream": False,
}
OPENAI_BODY = {
    "model": "gpt-4o-mini",
    "max_tokens": 64,
    "messages": [{"role": "user", "content": "What is my secret?"}],
    "stream": False,
}


def _response_text(path: str, response: httpx.Response) -> str:
    data = response.json()
    if path == "/v1/messages":
        return data["content"][0]["text"]
    return data["choices"][0]["message"]["content"]


def _marker_in(body: Any) -> str:
    match = _MEMORY_RE.search(json.dumps(body))
    return match.group(0) if match else "NO_MEMORY"


# ---------------------------------------------------------------------------
# A3-3: response cache partition + bypass when memory context can inject
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "header", ["x-headroom-user-id", "x-headroom-project-id", "x-headroom-cwd"]
)
def test_memory_identity_headers_partition_the_response_cache(header: str) -> None:
    assert compute_cache_partition({header: "scope-a"}) != compute_cache_partition(
        {header: "scope-b"}
    )


def test_memory_scope_partition_separates_scopes() -> None:
    creds = {"x-api-key": "shared-key"}
    assert compute_cache_partition(creds, memory_scope="scope-a") != compute_cache_partition(
        creds, memory_scope="scope-b"
    )


def _decision(*, inject: bool = True, mode_name: str = "live_zone_tail") -> SimpleNamespace:
    return SimpleNamespace(inject=inject, mode_name=mode_name)


def _handler_double(
    *, inject_context: bool = True, memory_mode: str = "auto_tail", unresolved: bool = False
) -> SimpleNamespace:
    def _is_unresolved(_ctx: Any) -> bool:
        return unresolved

    return SimpleNamespace(
        config=SimpleNamespace(inject_context=inject_context, mode=memory_mode),
        is_project_unresolved=_is_unresolved,
    )


def test_memory_context_injection_active_gates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from headroom.proxy.memory_scope import memory_context_injection_active

    good = {
        "decision": _decision(),
        "memory_handler": _handler_double(),
        "request_context": None,
        "mode": "token",
    }
    assert memory_context_injection_active(**good) is True
    assert memory_context_injection_active(**{**good, "mode": "cache"}) is False
    assert memory_context_injection_active(**{**good, "decision": _decision(inject=False)}) is False
    assert (
        memory_context_injection_active(**{**good, "decision": _decision(mode_name="disabled")})
        is False
    )
    assert (
        memory_context_injection_active(**{**good, "decision": _decision(mode_name="tool")})
        is False
    )
    assert (
        memory_context_injection_active(
            **{**good, "memory_handler": _handler_double(inject_context=False)}
        )
        is False
    )
    assert (
        memory_context_injection_active(
            **{**good, "memory_handler": _handler_double(memory_mode="tool")}
        )
        is False
    )
    assert (
        memory_context_injection_active(
            **{**good, "memory_handler": _handler_double(unresolved=True)}
        )
        is False
    )
    assert memory_context_injection_active(**{**good, "memory_handler": None}) is False
    monkeypatch.setenv("HEADROOM_MEMORY_INJECTION_MODE", "disabled")
    assert (
        memory_context_injection_active(**{**good, "decision": SimpleNamespace(inject=True)})
        is False
    )


def test_resolve_memory_scope_resolves_once_and_partitions_tracker() -> None:
    from headroom.proxy.memory_scope import resolve_memory_scope

    scope = SimpleNamespace(
        mode=SimpleNamespace(value="project"),
        project_key="proj-1",
        db_path="/tmp/proj-1/memory.db",
    )
    calls: list[Any] = []

    def _scope_for(ctx: Any) -> Any:
        calls.append(ctx)
        return scope

    def _unexpected(_ctx: Any) -> bool:
        raise AssertionError("is_project_unresolved consulted despite resolved scope")

    handler = SimpleNamespace(
        _router=SimpleNamespace(scope_for=_scope_for),
        config=SimpleNamespace(inject_context=True, mode=SimpleNamespace(value="auto_tail")),
        is_project_unresolved=_unexpected,
    )
    ctx = SimpleNamespace(headers={"x-headroom-project-id": "p"})
    memory_scope, tracker_partition = resolve_memory_scope(
        decision=_decision(),
        memory_handler=handler,
        user_id="alice",
        request_context=ctx,
        mode="token",
    )
    assert memory_scope is not None
    assert memory_scope == tracker_partition
    assert len(calls) == 1

    assert resolve_memory_scope(
        decision=_decision(),
        memory_handler=handler,
        user_id="alice",
        request_context=ctx,
        mode="cache",
    ) == (memory_scope, None)
    assert resolve_memory_scope(
        decision=_decision(inject=False),
        memory_handler=handler,
        user_id="alice",
        request_context=ctx,
        mode="token",
    ) == (None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "body", "reply"),
    [
        ("/v1/messages", ANTHROPIC_BODY, _anthropic_reply),
        ("/v1/chat/completions", OPENAI_BODY, _openai_reply),
    ],
    ids=["anthropic", "openai"],
)
@pytest.mark.parametrize(
    ("user_a", "project_a", "user_b", "project_b"),
    [
        ("alice", "project-a", "bob", "project-b"),
        ("alice", "project-a", "alice", "project-b"),
    ],
    ids=["cross-user", "cross-project"],
)
async def test_response_cache_does_not_share_entries_across_memory_scopes(
    tmp_path: Any,
    path: str,
    body: dict[str, Any],
    reply: Any,
    user_a: str,
    project_a: str,
    user_b: str,
    project_b: str,
) -> None:
    app = create_app(_config(tmp_path, mode="token", cache_enabled=True, optimize=False))
    proxy = app.state.proxy
    _install_memory_stub(proxy)
    forwarded: list[dict[str, Any]] = []

    async def _fake_retry(method, url, headers, req_body, stream=False, **kwargs):  # noqa: ANN001
        forwarded.append(copy.deepcopy(req_body))
        return reply(_marker_in(req_body))

    proxy._retry_request = _fake_retry
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 12345))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        resp_a = await client.post(path, headers=_headers(path, user_a, project_a), json=body)
        resp_b = await client.post(path, headers=_headers(path, user_b, project_b), json=body)

    assert resp_a.status_code == 200, resp_a.text
    assert resp_b.status_code == 200, resp_b.text
    marker_a = _memory_marker(user_a, project_a)
    marker_b = _memory_marker(user_b, project_b)
    text_a = _response_text(path, resp_a)
    text_b = _response_text(path, resp_b)
    assert marker_a in text_a
    assert marker_b in text_b
    assert marker_a not in text_b
    assert len(forwarded) == 2


@pytest.mark.asyncio
async def test_cache_mode_still_caches_without_injecting_memory(tmp_path: Any) -> None:
    app = create_app(_config(tmp_path, mode="cache", cache_enabled=True, optimize=False))
    proxy = app.state.proxy
    _install_memory_stub(proxy)
    forwarded: list[dict[str, Any]] = []

    async def _fake_retry(method, url, headers, req_body, stream=False, **kwargs):  # noqa: ANN001
        forwarded.append(copy.deepcopy(req_body))
        return _anthropic_reply("cached answer")

    proxy._retry_request = _fake_retry
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 12345))
    headers = _headers("/v1/messages", "alice", "project-a")
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        first = await client.post("/v1/messages", headers=headers, json=ANTHROPIC_BODY)
        second = await client.post("/v1/messages", headers=headers, json=ANTHROPIC_BODY)

    assert first.status_code == 200 and second.status_code == 200
    assert _response_text("/v1/messages", second) == "cached answer"
    assert len(forwarded) == 1
    assert "PRIVATE_MEMORY_" not in json.dumps(forwarded[0])


# ---------------------------------------------------------------------------
# A3-4: prefix tracker scope isolation + stripped replay snapshot
# ---------------------------------------------------------------------------


def _spy_trackers(proxy: Any) -> list[Any]:
    trackers: list[Any] = []
    real_resolve = proxy.session_tracker_store.resolve_tracker

    def _resolve(*args: Any, **kwargs: Any) -> Any:
        tracker = real_resolve(*args, **kwargs)
        trackers.append(tracker)
        return tracker

    proxy.session_tracker_store.resolve_tracker = _resolve
    return trackers


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "body", "reply"),
    [
        ("/v1/messages", ANTHROPIC_BODY, _anthropic_reply),
        ("/v1/chat/completions", OPENAI_BODY, _openai_reply),
    ],
    ids=["anthropic", "openai"],
)
async def test_prefix_replay_never_carries_memory_across_scopes(
    tmp_path: Any,
    path: str,
    body: dict[str, Any],
    reply: Any,
) -> None:
    app = create_app(_config(tmp_path, mode="token", cache_enabled=False, optimize=True))
    proxy = app.state.proxy
    _install_memory_stub(proxy)
    trackers = _spy_trackers(proxy)
    forwarded: list[dict[str, Any]] = []

    async def _fake_retry(method, url, headers, req_body, stream=False, **kwargs):  # noqa: ANN001
        forwarded.append(copy.deepcopy(req_body))
        return reply("same answer")

    proxy._retry_request = _fake_retry
    marker_a = _memory_marker("alice", "project-a")
    marker_b = _memory_marker("bob", "project-b")
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 12345))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        first = await client.post(path, headers=_headers(path, "alice", "project-a"), json=body)
        assert first.status_code == 200, first.text
        assert marker_a in json.dumps(forwarded[0])
        tracker_a = trackers[-1]
        snapshot = tracker_a.get_last_forwarded_messages()
        assert marker_a not in json.dumps(snapshot), "injected memory entered replay snapshot"

        # Scope B sends the exact raw history the tracker recorded for A,
        # plus a follow-up user turn.
        raw_history = tracker_a.get_last_original_messages()
        second_body = {
            **body,
            "messages": [*raw_history, {"role": "user", "content": "follow up"}],
        }
        second = await client.post(
            path, headers=_headers(path, "bob", "project-b"), json=second_body
        )

    assert second.status_code == 200, second.text
    assert marker_a not in json.dumps(forwarded[1])
    assert marker_b in json.dumps(forwarded[1])
    assert trackers[-1] is not tracker_a


@dataclass
class _SSEStream(httpx.AsyncByteStream):
    data: bytes

    async def __aiter__(self):
        for start in range(0, len(self.data), 64):
            yield self.data[start : start + 64]


class _CapturingSSETransport(httpx.AsyncBaseTransport):
    def __init__(self, sse: bytes) -> None:
        self.sse = sse
        self.bodies: list[dict[str, Any]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        raw = b""
        async for chunk in request.stream:
            raw += chunk
        self.bodies.append(json.loads(raw))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_SSEStream(self.sse),
        )


ANTHROPIC_SSE = (
    b"event: message_start\n"
    b'data: {"type":"message_start","message":{"id":"msg_s","type":"message",'
    b'"role":"assistant","model":"claude","content":[],"usage":{"input_tokens":20,'
    b'"output_tokens":0,"cache_read_input_tokens":0,"cache_creation_input_tokens":0}}}\n\n'
    b"event: content_block_start\n"
    b'data: {"type":"content_block_start","index":0,'
    b'"content_block":{"type":"text","text":""}}\n\n'
    b"event: content_block_delta\n"
    b'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta",'
    b'"text":"streamed answer"}}\n\n'
    b"event: content_block_stop\n"
    b'data: {"type":"content_block_stop","index":0}\n\n'
    b"event: message_delta\n"
    b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
    b'"usage":{"output_tokens":2}}\n\n'
    b"event: message_stop\n"
    b'data: {"type":"message_stop"}\n\n'
)

OPENAI_SSE = (
    b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,'
    b'"model":"gpt-4o-mini","choices":[{"index":0,"delta":{"role":"assistant",'
    b'"content":"streamed answer"},"finish_reason":null}]}\n\n'
    b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,'
    b'"model":"gpt-4o-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],'
    b'"usage":{"prompt_tokens":20,"completion_tokens":2,"total_tokens":22}}\n\n'
    b"data: [DONE]\n\n"
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "model", "sse"),
    [
        ("/v1/messages", "claude-haiku-4-5", ANTHROPIC_SSE),
        ("/v1/chat/completions", "gpt-4o-mini", OPENAI_SSE),
    ],
    ids=["anthropic", "openai"],
)
async def test_streaming_prefix_replay_never_carries_memory_across_scopes(
    tmp_path: Any,
    path: str,
    model: str,
    sse: bytes,
) -> None:
    app = create_app(_config(tmp_path, mode="token", cache_enabled=False, optimize=True))
    proxy = app.state.proxy
    _install_memory_stub(proxy)
    trackers = _spy_trackers(proxy)
    upstream = _CapturingSSETransport(sse)
    proxy.http_client = httpx.AsyncClient(transport=upstream)
    proxy.http_client_h1 = proxy.http_client
    body = {
        "model": model,
        "max_tokens": 64,
        "stream": True,
        "messages": [{"role": "user", "content": "What is my secret?"}],
    }
    marker_a = _memory_marker("alice", "project-a")
    marker_b = _memory_marker("bob", "project-b")
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 12345))
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            async with client.stream(
                "POST",
                path,
                headers=_headers(path, "alice", "project-a"),
                json=body,
            ) as first:
                await first.aread()
                assert first.status_code == 200
            assert marker_a in json.dumps(upstream.bodies[0])
            tracker_a = trackers[-1]
            snapshot = tracker_a.get_last_forwarded_messages()
            assert marker_a not in json.dumps(snapshot), (
                "injected memory entered streaming replay snapshot"
            )

            raw_history = tracker_a.get_last_original_messages()
            second_body = {
                **body,
                "messages": [*raw_history, {"role": "user", "content": "follow up"}],
            }
            async with client.stream(
                "POST",
                path,
                headers=_headers(path, "bob", "project-b"),
                json=second_body,
            ) as second:
                await second.aread()
                assert second.status_code == 200
    finally:
        await proxy.http_client.aclose()

    assert marker_a not in json.dumps(upstream.bodies[1])
    assert marker_b in json.dumps(upstream.bodies[1])
    assert trackers[-1] is not tracker_a


class _AppendSteeringOnPreSend:
    """Pipeline extension that mutates the user text after memory injection."""

    def on_pipeline_event(self, event: Any) -> Any:
        from headroom.pipeline import PipelineStage

        if event.stage is PipelineStage.PRE_SEND and event.messages:
            for message in reversed(event.messages):
                if not isinstance(message, dict):
                    continue
                content = message.get("content")
                if isinstance(content, str):
                    message["content"] = content + "\n\nSTEERING_AFTER_INJECTION"
                    break
                if isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and isinstance(block.get("text"), str):
                            block["text"] = block["text"] + "\n\nSTEERING_AFTER_INJECTION"
                            break
                    break
        return event


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "body", "reply"),
    [
        ("/v1/messages", ANTHROPIC_BODY, _anthropic_reply),
        ("/v1/chat/completions", OPENAI_BODY, _openai_reply),
    ],
    ids=["anthropic", "openai"],
)
async def test_hook_mutated_user_text_still_strips_injected_memory(
    tmp_path: Any,
    path: str,
    body: dict[str, Any],
    reply: Any,
) -> None:
    app = create_app(_config(tmp_path, mode="token", cache_enabled=False, optimize=False))
    proxy = app.state.proxy
    _install_memory_stub(proxy)
    trackers = _spy_trackers(proxy)
    proxy.pipeline_extensions.add(_AppendSteeringOnPreSend())

    async def _fake_retry(method, url, headers, req_body, stream=False, **kwargs):  # noqa: ANN001
        return reply("same answer")

    proxy._retry_request = _fake_retry
    marker_a = _memory_marker("alice", "project-a")
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 12345))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        response = await client.post(path, headers=_headers(path, "alice", "project-a"), json=body)
    assert response.status_code == 200, response.text
    snapshot = json.dumps(trackers[-1].get_last_forwarded_messages())
    assert marker_a not in snapshot
    assert "STEERING_AFTER_INJECTION" in snapshot


class _RewritePromptKeepingMemorySuffixOnPreSend:
    """PRE_SEND hook that rewrites the prompt anchor but keeps the memory suffix."""

    def on_pipeline_event(self, event: Any) -> Any:
        from headroom.pipeline import PipelineStage

        if event.stage is PipelineStage.PRE_SEND and event.messages:
            for message in reversed(event.messages):
                if not isinstance(message, dict):
                    continue
                content = message.get("content")
                if isinstance(content, str) and content.startswith("What is my secret?\n\n"):
                    message["content"] = "rewritten prompt" + content[len("What is my secret?") :]
                    break
        return event


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "body", "reply"),
    [
        ("/v1/messages", ANTHROPIC_BODY, _anthropic_reply),
        ("/v1/chat/completions", OPENAI_BODY, _openai_reply),
    ],
    ids=["anthropic", "openai"],
)
async def test_hook_rewritten_prompt_skips_unaccounted_replay_snapshot(
    tmp_path: Any,
    path: str,
    body: dict[str, Any],
    reply: Any,
) -> None:
    app = create_app(_config(tmp_path, mode="token", cache_enabled=False, optimize=False))
    proxy = app.state.proxy
    _install_memory_stub(proxy)
    trackers = _spy_trackers(proxy)
    proxy.pipeline_extensions.add(_RewritePromptKeepingMemorySuffixOnPreSend())
    forwarded: list[dict[str, Any]] = []

    async def _fake_retry(method, url, headers, req_body, stream=False, **kwargs):  # noqa: ANN001
        forwarded.append(copy.deepcopy(req_body))
        return reply("same answer")

    proxy._retry_request = _fake_retry
    marker_a = _memory_marker("alice", "project-a")
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 12345))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        response = await client.post(path, headers=_headers(path, "alice", "project-a"), json=body)
    assert response.status_code == 200, response.text
    sent = json.dumps(forwarded[0])
    assert marker_a in sent
    assert "rewritten prompt" in sent
    assert trackers[-1].get_last_forwarded_messages() == []


_CACHE_WRITE = {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 3200}
_CACHE_ZERO = {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}


def _usage_events(usage: dict[str, int]) -> list[dict[str, Any]]:
    """A streamed Anthropic answer whose message_start reports ``usage``."""
    message = {"id": "m", "type": "message", "role": "assistant", "content": [], "usage": usage}
    text = {"type": "text_delta", "text": "ok"}
    return [
        {"type": "message_start", "message": message},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {"type": "content_block_delta", "index": 0, "delta": text},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 2},
        },
        {"type": "message_stop"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["json", "stream", "backend-json", "backend-stream"])
@pytest.mark.parametrize(
    ("first", "skipped", "cold"),
    [
        (_CACHE_WRITE, _CACHE_ZERO, True),
        (_CACHE_ZERO, {}, False),
        (_CACHE_ZERO, {"cache_read_input_tokens": 0}, False),
        (_CACHE_ZERO, _CACHE_WRITE, False),
    ],
    ids=["warm-to-cold", "cold-to-missing", "cold-to-lone-zero", "cold-to-warm"],
)
async def test_a_skipped_snapshot_still_prices_the_next_resume(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    first: dict[str, int],
    skipped: dict[str, int],
    cold: bool,
) -> None:
    """A hook rewrites turn 2's injected prompt, so its snapshot is skipped. Turn 3
    is priced by turn 2's cache counters, and turn 2's messages are not kept."""
    from headroom.backends.base import BackendResponse, StreamEvent

    usages = iter([{"input_tokens": 20, "output_tokens": 2, **u} for u in (first, skipped, first)])
    sent: list[str] = []

    def reply() -> dict[str, Any]:
        return {**_anthropic_reply("ok").json(), "usage": next(usages)}

    class _Backend:
        name = "bedrock"

        def map_model_id(self, model: str) -> str:
            return model

        def supports_model(self, model: str) -> bool:
            return True

        async def send_message(self, body: Any, headers: Any) -> BackendResponse:
            sent.append(json.dumps(body))
            return BackendResponse(body=reply())

        async def stream_message(self, body: Any, headers: Any) -> Any:
            sent.append(json.dumps(body))
            for event in _usage_events(next(usages)):
                yield StreamEvent(event_type=event["type"], data=event)

    async def upstream(request: httpx.Request) -> httpx.Response:
        sent.append((await request.aread()).decode())
        events = _usage_events(next(usages))
        sse = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=_SSEStream(sse.encode())
        )

    async def retry(method, url, headers, req_body, stream=False, **kwargs):  # noqa: ANN001
        sent.append(json.dumps(req_body))
        return httpx.Response(200, json=reply())

    config = _config(tmp_path, cache_enabled=False, optimize=True)
    if route.startswith("backend"):
        monkeypatch.setattr("headroom.proxy.server.AnyLLMBackend", lambda *a, **k: _Backend())
        config.backend, config.anyllm_provider = "anyllm", "anthropic"
    app = create_app(config)
    proxy = app.state.proxy
    _install_memory_stub(proxy)
    trackers = _spy_trackers(proxy)
    proxy.pipeline_extensions.add(_RewritePromptKeepingMemorySuffixOnPreSend())
    proxy._retry_request = retry
    proxy.http_client = proxy.http_client_h1 = httpx.AsyncClient(
        transport=httpx.MockTransport(upstream)
    )
    cache_cold: list[bool] = []
    resumed: list[str] = []
    real_apply = proxy.anthropic_pipeline.apply

    def apply(*args: Any, **kwargs: Any) -> Any:
        cache_cold.append(kwargs["cache_cold"])
        resumed.append(json.dumps(trackers[-1].get_last_forwarded_messages()))
        return real_apply(*args, **kwargs)

    proxy.anthropic_pipeline.apply = apply
    answer = {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}
    messages: list[dict[str, Any]] = []
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 12345))
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            for prompt in ("hello " * 400, "What is my secret?", "thanks"):
                messages.append({"role": "user", "content": prompt})
                response = await client.post(
                    "/v1/messages",
                    headers=_headers("/v1/messages", "alice", "project-a"),
                    json={
                        **ANTHROPIC_BODY,
                        "messages": messages,
                        "stream": route.endswith("stream"),
                    },
                )
                assert response.status_code == 200, response.text
                messages.append(answer)
    finally:
        await proxy.http_client.aclose()

    assert len({id(tracker) for tracker in trackers}) == 1
    assert "rewritten prompt" in sent[1]
    assert _memory_marker("alice", "project-a") in sent[1]
    assert cache_cold[1:] == [first is _CACHE_ZERO, cold]
    assert "hello" in resumed[1]
    assert resumed[2] == resumed[1]


async def _json_turns_cold(
    tmp_path: Any,
    second_prompt: str,
    replies: list[httpx.Response | Exception],
    *,
    continue_by: str = "",
    prompts_after: tuple[str, ...] = ("thanks",),
    on_proxy: Any = None,
) -> list[bool]:
    """Three JSON turns, the second given ``second_prompt``; what each was priced as.

    ``replies`` are the upstream's, in order; an exception is raised. ``continue_by`` names what makes
    the proxy call upstream again inside turn 2.
    """
    from headroom.proxy.turn_hooks import clear_turn_hooks, register_turn_hook

    queue = iter(replies)
    config = _config(tmp_path, cache_enabled=False, optimize=True)
    config.memory_inject_tools = continue_by == "memory"
    config.ccr_handle_responses = continue_by == "retrieval"
    app = create_app(config)
    proxy = app.state.proxy
    _install_memory_stub(proxy)
    proxy.pipeline_extensions.add(_RewritePromptKeepingMemorySuffixOnPreSend())

    def answer(*_: Any) -> httpx.Response:
        reply = next(queue)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def retry(method, url, headers, req_body, stream=False, **kwargs):  # noqa: ANN001
        return answer()

    async def run_memory(response: Any, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        return [
            {"type": "tool_result", "tool_use_id": block["id"], "content": "ok"}
            for block in response["content"]
            if block["type"] == "tool_use"
        ]

    class _RedriveToolUse:
        async def on_response(self, ctx: Any, response: Any, call_model: Any) -> Any:
            if response.get("stop_reason") != "tool_use":
                return None
            return await call_model(ctx.messages)

    proxy._retry_request = retry
    proxy.memory_handler.handle_memory_tool_calls = run_memory
    proxy.http_client = proxy.http_client_h1 = httpx.AsyncClient(
        transport=httpx.MockTransport(answer)
    )
    if continue_by == "hook":
        register_turn_hook(_RedriveToolUse())
    if on_proxy is not None:
        on_proxy(proxy)
    cold: list[bool] = []
    real_apply = proxy.anthropic_pipeline.apply

    def apply(*args: Any, **kwargs: Any) -> Any:
        cold.append(kwargs["cache_cold"])
        return real_apply(*args, **kwargs)

    proxy.anthropic_pipeline.apply = apply
    messages: list[dict[str, Any]] = []
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 12345))
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            for prompt in ("hello " * 400, second_prompt, *prompts_after):
                messages.append({"role": "user", "content": prompt})
                await client.post(
                    "/v1/messages",
                    headers=_headers("/v1/messages", "alice", "project-a"),
                    json={**ANTHROPIC_BODY, "messages": messages},
                )
                messages.append({"role": "assistant", "content": [{"type": "text", "text": "ok"}]})
    finally:
        clear_turn_hooks()
        await proxy.http_client.aclose()
    assert next(queue, None) is None, "the proxy made fewer upstream calls than scripted"
    return cold


def _json_reply(usage: dict[str, int], tool: str = "") -> httpx.Response:
    payload = _anthropic_reply("ok").json()
    payload["usage"] = {"input_tokens": 20, "output_tokens": 2, **usage}
    if tool:
        call = {"type": "tool_use", "id": "toolu_1", "name": tool, "input": {"hash": "a" * 24}}
        payload.update(content=[*payload["content"], call], stop_reason="tool_use")
    return httpx.Response(200, json=payload)


_SECOND_PROMPTS = pytest.mark.parametrize(
    "second_prompt", ["What is my secret?", "plain question"], ids=["skipped", "recorded"]
)


_CONTINUATIONS = pytest.mark.parametrize(
    ("continue_by", "tool"),
    [("memory", "memory_save"), ("retrieval", "headroom_retrieve"), ("hook", "client_tool")],
    ids=["memory", "retrieval", "hook"],
)


def _error(kind: str) -> dict[str, Any]:
    return {"type": "error", "error": {"type": kind, "message": "bad"}}


def _sse_reply(*events: dict[str, Any]) -> httpx.Response:
    body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=body)


@pytest.mark.asyncio
@_SECOND_PROMPTS
@_CONTINUATIONS
@pytest.mark.parametrize(
    ("round_1", "round_2", "cold"),
    [
        (_CACHE_WRITE, _CACHE_ZERO, False),
        ({}, _CACHE_ZERO, False),
        (_CACHE_ZERO, {}, False),
        (_CACHE_ZERO, _CACHE_ZERO, True),
    ],
    ids=["warm-zero", "missing-zero", "zero-missing", "zero-zero"],
)
async def test_a_continued_json_turn_is_cold_only_when_every_round_reports_zeros(
    tmp_path: Any,
    second_prompt: str,
    continue_by: str,
    tool: str,
    round_1: dict[str, int],
    round_2: dict[str, int],
    cold: bool,
) -> None:
    """Turn 2 takes two upstream calls; the last call's counters alone do not decide."""
    replies = [
        _json_reply(_CACHE_WRITE),
        _json_reply(round_1, tool),
        _json_reply(round_2),
        _json_reply(_CACHE_WRITE),
    ]
    seen = await _json_turns_cold(tmp_path, second_prompt, replies, continue_by=continue_by)
    assert seen[1:] == [False, cold]


@pytest.mark.asyncio
@_SECOND_PROMPTS
async def test_a_rejected_json_turn_keeps_the_cold_mark(tmp_path: Any, second_prompt: str) -> None:
    """Turn 1 cached nothing and turn 2 gets a 400: turn 3 is still priced cold."""
    replies = [
        _json_reply(_CACHE_ZERO),
        httpx.Response(400, json=_error("invalid_request_error")),
        _json_reply(_CACHE_WRITE),
    ]
    assert (await _json_turns_cold(tmp_path, second_prompt, replies))[1:] == [True, True]


@pytest.mark.asyncio
@_SECOND_PROMPTS
@_CONTINUATIONS
@pytest.mark.parametrize(
    ("round_1", "cold"), [(_CACHE_WRITE, False), (_CACHE_ZERO, True)], ids=["warm", "zero"]
)
async def test_a_rejected_continuation_leaves_the_first_round_to_decide(
    tmp_path: Any,
    second_prompt: str,
    continue_by: str,
    tool: str,
    round_1: dict[str, int],
    cold: bool,
) -> None:
    replies = [
        _json_reply(_CACHE_ZERO),
        _json_reply(round_1, tool),
        httpx.Response(400, json=_error("invalid_request_error")),
        _json_reply(_CACHE_WRITE),
    ]
    seen = await _json_turns_cold(tmp_path, second_prompt, replies, continue_by=continue_by)
    assert seen[1:] == [True, cold]


@pytest.mark.asyncio
@_SECOND_PROMPTS
@_CONTINUATIONS
@pytest.mark.parametrize("failure", ["unparseable", "server-error", "in-band", "cut", "timeout"])
async def test_a_continuation_that_fails_after_it_may_have_run_is_not_cold(
    tmp_path: Any, second_prompt: str, continue_by: str, tool: str, failure: str
) -> None:
    """Round 1 reports zeros and round 2 may have written the cache before it failed."""
    begin = {"type": "message_start", "message": _json_reply(_CACHE_WRITE).json()}
    failed = {
        "unparseable": httpx.Response(200, text="not json"),
        "server-error": httpx.Response(500, json=_error("api_error")),
        # Answered as a 429, yet the stream had started.
        "in-band": _sse_reply(begin, _error("rate_limit_error")),
        "cut": _sse_reply(begin),
        "timeout": httpx.ReadTimeout("slow"),
    }[failure]
    replies = [
        _json_reply(_CACHE_WRITE),
        _json_reply(_CACHE_ZERO, tool),
        failed,
        _json_reply(_CACHE_WRITE),
    ]
    seen = await _json_turns_cold(tmp_path, second_prompt, replies, continue_by=continue_by)
    assert seen[1:] == [False, False]


@pytest.mark.asyncio
@_SECOND_PROMPTS
async def test_a_rejected_continuation_keeps_the_cache_key_of_its_turn(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, second_prompt: str
) -> None:
    """Round 1 ran, so turn 3's miss is compared with turn 2's request, not with nothing."""
    from headroom.cache.prefix_tracker import PrefixCacheTracker

    compared: list[Any] = []
    real = PrefixCacheTracker.classify_cache_miss

    def classify(self: Any, **kwargs: Any) -> Any:
        compared.append(self._request_key_fingerprint())
        return real(self, **kwargs)

    monkeypatch.setattr(PrefixCacheTracker, "classify_cache_miss", classify)
    replies = [
        _json_reply(_CACHE_WRITE),
        _json_reply(_CACHE_WRITE, "memory_save"),
        httpx.Response(400, json=_error("invalid_request_error")),
        _json_reply(_CACHE_WRITE),
    ]
    await _json_turns_cold(tmp_path, second_prompt, replies, continue_by="memory")
    # Turn 1 and turn 3: turn 2 ended in an error, which has no counters to classify.
    assert len(compared) == 2
    assert compared[1] is not None


class _ShortenFirstMessageOnPreSend:
    def on_pipeline_event(self, event: Any) -> Any:
        from headroom.pipeline import PipelineStage

        if event.stage is PipelineStage.PRE_SEND and len(event.messages or []) > 1:
            event.messages[0]["content"] = "hello"
        return event


@pytest.mark.asyncio
@_SECOND_PROMPTS
@pytest.mark.parametrize("status", [400, 429])
async def test_rejected_json_turns_record_no_cache_miss_or_bust(
    tmp_path: Any, monkeypatch: Any, second_prompt: str, status: int
) -> None:
    """A client repeating a rejected request must not count a miss each time."""
    recorded: list[str] = []

    def watch(proxy: Any) -> None:
        async def bust(*args: Any) -> None:
            recorded.append("bust")

        async def miss(*args: Any, **kwargs: Any) -> None:
            recorded.append("miss")

        proxy.metrics.record_cache_bust = bust
        proxy.metrics.record_cache_miss_attribution = miss
        monkeypatch.setattr(
            "headroom.cache.ttl_observations.record_cache_observation",
            lambda *, attribution, **kwargs: (
                recorded.append("observation") if attribution.is_miss else None
            ),
        )
        # A bust is only counted on a turn that saved tokens.
        proxy.pipeline_extensions.add(_ShortenFirstMessageOnPreSend())

    async def run(folder: str, repeats: int, last: dict[str, int]) -> list[str]:
        recorded.clear()
        rejected = [httpx.Response(status, json=_error("rejected")) for _ in range(repeats)]
        await _json_turns_cold(
            tmp_path / folder,
            second_prompt,
            [_json_reply(_CACHE_WRITE), *rejected, _json_reply(last)],
            prompts_after=("thanks",) * repeats,
            on_proxy=watch,
        )
        return list(recorded)

    assert await run("rejected", 3, {**_CACHE_ZERO, "cache_read_input_tokens": 3200}) == []
    # The same turn answered 200 with no cache read is counted.
    assert sorted(await run("control", 1, _CACHE_ZERO)) == ["bust", "miss", "observation"]


def _gemini_reply() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": "same answer"}]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 20,
                "candidatesTokenCount": 2,
                "totalTokenCount": 22,
                "cachedContentTokenCount": 0,
            },
        },
    )


def _gemini_headers(user: str, project: str) -> dict[str, str]:
    return {
        "x-headroom-user-id": user,
        "x-headroom-project-id": project,
    }


def _gemini_body() -> dict[str, Any]:
    return {"contents": [{"role": "user", "parts": [{"text": "What is my secret?"}]}]}


_GEMINI_URL = "/v1beta/models/gemini-pro:generateContent?key=test-key"


@pytest.mark.asyncio
async def test_gemini_cache_mode_skips_memory_injection(tmp_path: Any) -> None:
    app = create_app(_config(tmp_path, mode="cache", cache_enabled=False, optimize=False))
    proxy = app.state.proxy
    _install_memory_stub(proxy)
    forwarded: list[dict[str, Any]] = []

    async def _fake_retry(method, url, headers, req_body, stream=False, **kwargs):  # noqa: ANN001
        forwarded.append(copy.deepcopy(req_body))
        return _gemini_reply()

    proxy._retry_request = _fake_retry
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 12345))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        response = await client.post(
            _GEMINI_URL,
            headers=_gemini_headers("alice", "project-a"),
            json=_gemini_body(),
        )
    assert response.status_code == 200, response.text
    assert "PRIVATE_MEMORY_" not in json.dumps(forwarded[0])


@pytest.mark.asyncio
async def test_gemini_prefix_replay_never_carries_memory_across_scopes(
    tmp_path: Any,
) -> None:
    app = create_app(_config(tmp_path, mode="token", cache_enabled=False, optimize=True))
    proxy = app.state.proxy
    _install_memory_stub(proxy)
    trackers = _spy_trackers(proxy)
    forwarded: list[dict[str, Any]] = []

    async def _fake_retry(method, url, headers, req_body, stream=False, **kwargs):  # noqa: ANN001
        forwarded.append(copy.deepcopy(req_body))
        return _gemini_reply()

    proxy._retry_request = _fake_retry
    body = _gemini_body()
    marker_a = _memory_marker("alice", "project-a")
    marker_b = _memory_marker("bob", "project-b")
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 12345))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        first = await client.post(
            _GEMINI_URL,
            headers=_gemini_headers("alice", "project-a"),
            json=body,
        )
        assert first.status_code == 200, first.text
        assert marker_a in json.dumps(forwarded[0])
        tracker_a = trackers[-1]
        assert marker_a not in json.dumps(tracker_a.get_last_forwarded_messages())
        second_body = {
            "contents": [
                *body["contents"],
                {"role": "user", "parts": [{"text": "follow up"}]},
            ]
        }
        second = await client.post(
            _GEMINI_URL,
            headers=_gemini_headers("bob", "project-b"),
            json=second_body,
        )
    assert second.status_code == 200, second.text
    assert marker_a not in json.dumps(forwarded[1])
    assert marker_b in json.dumps(forwarded[1])
    assert trackers[-1] is not tracker_a


@pytest.mark.asyncio
async def test_same_scope_repeat_keeps_memory_with_system_only_cache_usage(
    tmp_path: Any,
) -> None:
    """A system-only cache read must not freeze the memory-bearing user turn.

    The stripped replay snapshot is shorter than the forwarded message; token
    counts for ``update_from_response`` must come from the forwarded (with
    memory) bytes, else the user turn is marked frozen and the repeat drops
    its recalled memory context.
    """
    app = create_app(_config(tmp_path, mode="token", cache_enabled=False, optimize=False))
    proxy = app.state.proxy
    _install_memory_stub(proxy)
    trackers = _spy_trackers(proxy)
    forwarded: list[dict[str, Any]] = []

    async def _fake_retry(method, url, headers, req_body, stream=False, **kwargs):  # noqa: ANN001
        forwarded.append(copy.deepcopy(req_body))
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "same answer"}],
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 20,
                    "output_tokens": 2,
                    # The system-only breakpoint caches ~1100 prompt tokens;
                    # the raw user message is ~1068 estimated tokens and the
                    # memory-injected forwarded form is ~1280.
                    "cache_read_input_tokens": 1100,
                    "cache_creation_input_tokens": 0,
                },
            },
        )

    proxy._retry_request = _fake_retry
    body = {
        "model": "claude-haiku-4-5",
        "max_tokens": 64,
        "system": [
            {"type": "text", "text": "You are helpful.", "cache_control": {"type": "ephemeral"}}
        ],
        "messages": [{"role": "user", "content": "x" * 3720}],
        "stream": False,
    }
    headers = _headers("/v1/messages", "alice", "project-a")
    marker_a = _memory_marker("alice", "project-a")
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 12345))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        first = await client.post("/v1/messages", headers=headers, json=body)
        assert first.status_code == 200, first.text
        assert marker_a in json.dumps(forwarded[0])
        assert trackers[-1].get_frozen_message_count() == 0
        second = await client.post("/v1/messages", headers=headers, json=body)
    assert second.status_code == 200, second.text
    assert marker_a in json.dumps(forwarded[1])


def test_message_token_counts_use_forwarded_memory_bytes() -> None:
    from headroom.cache.prefix_tracker import PrefixCacheTracker
    from headroom.proxy.memory_scope import message_token_counts_for_stripped_snapshot

    injected = "MEMORY" * 100
    forwarded_user = {"role": "user", "content": f"question\n\n{injected}"}
    assistant = {"role": "assistant", "content": "ok"}
    counts = message_token_counts_for_stripped_snapshot(
        None, [forwarded_user], injected, extra_messages=(assistant,)
    )
    assert counts == PrefixCacheTracker._estimate_message_tokens([forwarded_user, assistant])
    assert message_token_counts_for_stripped_snapshot(None, [forwarded_user], None) is None


def test_strip_injected_memory_only_removes_the_appended_suffix() -> None:
    from headroom.proxy.memory_scope import strip_injected_memory

    injected = "PRIVATE_MEMORY_block"
    messages = [
        {"role": "user", "content": f"question\n\n{injected}"},
        {"role": "assistant", "content": "reply"},
    ]
    assert strip_injected_memory(messages, injected) == [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "reply"},
    ]
    # Later hook text appended after the block must survive; the block still goes.
    mutated = [{"role": "user", "content": f"question\n\n{injected}\n\nSTEERING"}]
    assert strip_injected_memory(mutated, injected) == [
        {"role": "user", "content": "question\n\nSTEERING"}
    ]
    user_authored = [{"role": "user", "content": f"my own {injected}"}]
    assert strip_injected_memory(user_authored, injected) is user_authored
    blocks = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"question\n\n{injected}"},
                {"type": "text", "text": "tail"},
            ],
        }
    ]
    assert strip_injected_memory(blocks, injected) == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "question"},
                {"type": "text", "text": "tail"},
            ],
        }
    ]


def test_strip_injected_memory_targets_injected_block_not_earlier_cached_quote() -> None:
    """A cached user block quoting memory text must not be the block stripped."""
    from headroom.proxy.memory_scope import strip_injected_memory

    injected = "PRIVATE_MEMORY_TEST"
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": f"client quote\n\n{injected}",
                    "cache_control": {"type": "ephemeral"},
                },
                {"type": "text", "text": f"question\n\n{injected}"},
            ],
        }
    ]
    assert strip_injected_memory(messages, injected) == [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": f"client quote\n\n{injected}",
                    "cache_control": {"type": "ephemeral"},
                },
                {"type": "text", "text": "question"},
            ],
        }
    ]


def test_strip_injected_memory_uses_captured_anchor_for_cached_first_block() -> None:
    from headroom.proxy.helpers import append_text_to_latest_user_chat_message
    from headroom.proxy.memory_scope import capture_injected_memory, strip_injected_memory

    injected = "PRIVATE_MEMORY_TEST"
    before = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "question", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "tail"},
            ],
        }
    ]
    after, bytes_appended = append_text_to_latest_user_chat_message(before, injected)
    assert bytes_appended
    captured = capture_injected_memory(before, after, injected)
    assert captured.anchor_text == "question"
    assert strip_injected_memory(after, captured) == before


@pytest.mark.asyncio
async def test_openai_chat_cached_first_block_strips_memory_from_injected_block(
    tmp_path: Any,
) -> None:
    app = create_app(_config(tmp_path, mode="token", cache_enabled=False, optimize=False))
    proxy = app.state.proxy
    _install_memory_stub(proxy)
    trackers = _spy_trackers(proxy)
    forwarded: list[dict[str, Any]] = []

    async def _fake_retry(method, url, headers, req_body, stream=False, **kwargs):  # noqa: ANN001
        forwarded.append(copy.deepcopy(req_body))
        return _openai_reply("same answer")

    proxy._retry_request = _fake_retry
    body = {
        "model": "gpt-4o-mini",
        "max_tokens": 64,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "question", "cache_control": {"type": "ephemeral"}},
                    {"type": "text", "text": "tail"},
                ],
            }
        ],
    }
    marker = _memory_marker("alice", "project-a")
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 12345))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        response = await client.post(
            "/v1/chat/completions",
            headers=_headers("/v1/chat/completions", "alice", "project-a"),
            json=body,
        )
    assert response.status_code == 200, response.text
    forwarded_blocks = forwarded[0]["messages"][0]["content"]
    assert marker in forwarded_blocks[0]["text"]
    assert forwarded_blocks[1]["text"] == "tail"

    snapshot = trackers[-1].get_last_forwarded_messages()
    blocks = snapshot[0]["content"]
    assert blocks[0]["text"] == "question"
    assert blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert blocks[1] == {"type": "text", "text": "tail"}
    assert marker not in json.dumps(snapshot)


@pytest.mark.asyncio
async def test_anthropic_repair_keeps_original_question_and_strips_memory(
    tmp_path: Any,
) -> None:
    app = create_app(_config(tmp_path, mode="token", cache_enabled=False, optimize=False))
    proxy = app.state.proxy
    _install_memory_stub(proxy)
    trackers = _spy_trackers(proxy)
    forwarded: list[dict[str, Any]] = []

    async def _fake_retry(method, url, headers, req_body, stream=False, **kwargs):  # noqa: ANN001
        forwarded.append(copy.deepcopy(req_body))
        return _anthropic_reply("same answer")

    proxy._retry_request = _fake_retry
    body = {
        "model": "claude-haiku-4-5",
        "max_tokens": 64,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "earlier question",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "headroom_retrieve",
                        "input": {"hash": "deadbeef"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": "retrieved data",
                    },
                    {"type": "text", "text": "question"},
                ],
            },
        ],
    }
    marker = _memory_marker("alice", "project-a")
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 12345))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        response = await client.post(
            "/v1/messages",
            headers=_headers("/v1/messages", "alice", "project-a"),
            json=body,
        )
    assert response.status_code == 200, response.text
    assert marker in json.dumps(forwarded[0])

    snapshot = trackers[-1].get_last_forwarded_messages()
    assert marker not in json.dumps(snapshot)
    last_user = [m for m in snapshot if isinstance(m, dict) and m.get("role") == "user"][-1]
    texts = [
        block["text"]
        for block in last_user["content"]
        if isinstance(block, dict) and isinstance(block.get("text"), str)
    ]
    assert "question" in texts
    assert any("retrieved data" in text for text in texts)


def test_strip_injected_memory_uses_verified_location_for_cached_quote() -> None:
    from headroom.proxy.memory_scope import (
        InjectedMemory,
        strip_injected_memory,
        strip_injected_memory_for_snapshot,
    )

    injected = "PRIVATE_MEMORY_TEST"
    quote = f"question\n\n{injected}"
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": quote, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": quote},
            ],
        }
    ]
    located = InjectedMemory(
        text=injected,
        anchor_text="question",
        message_index=0,
        block_index=1,
    )
    assert strip_injected_memory(messages, located) == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": quote, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "question"},
            ],
        }
    ]
    # Without a recorded location, never guess a matching block.
    ambiguous = InjectedMemory(text=injected, anchor_text="question")
    assert strip_injected_memory(messages, ambiguous) == messages
    assert strip_injected_memory_for_snapshot(messages, ambiguous) is None
    # A rewritten anchor no longer proves identity at the recorded location;
    # skip the snapshot rather than trim a different client block.
    rewritten_messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": quote, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": f"rewritten prompt\n\n{injected}"},
            ],
        }
    ]
    rewritten = InjectedMemory(
        text=injected, anchor_text="question", message_index=0, block_index=1
    )
    assert strip_injected_memory_for_snapshot(rewritten_messages, rewritten) is None
    # A location that no longer carries the memory leaves the snapshot unaccounted.
    unaccounted_messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "question", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "rewritten prompt"},
            ],
        }
    ]
    unaccounted = InjectedMemory(
        text=injected, anchor_text="question", message_index=0, block_index=1
    )
    assert strip_injected_memory_for_snapshot(unaccounted_messages, unaccounted) is None


@pytest.mark.asyncio
async def test_anthropic_cached_quote_keeps_injected_block_targeted(tmp_path: Any) -> None:
    from headroom.memory.storage_router import RequestContext

    app = create_app(_config(tmp_path, mode="token", cache_enabled=False, optimize=False))
    proxy = app.state.proxy
    _install_memory_stub(proxy)
    trackers = _spy_trackers(proxy)
    forwarded: list[dict[str, Any]] = []

    async def _fake_retry(method, url, headers, req_body, stream=False, **kwargs):  # noqa: ANN001
        forwarded.append(copy.deepcopy(req_body))
        return _anthropic_reply("same answer")

    memory_context = await proxy.memory_handler.search_and_format_context(
        "alice",
        [{"role": "user", "content": "question"}],
        request_context=RequestContext(
            headers={"x-headroom-project-id": "project-a"},
            system_prompt="",
            base_user_id="alice",
            project_root_override=None,
        ),
    )
    assert memory_context
    quote = f"question\n\n{memory_context}"
    body = {
        "model": "claude-haiku-4-5",
        "max_tokens": 64,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": quote,
                        "cache_control": {"type": "ephemeral"},
                    },
                    {"type": "text", "text": "question"},
                ],
            }
        ],
    }
    proxy._retry_request = _fake_retry
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 12345))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        response = await client.post(
            "/v1/messages",
            headers=_headers("/v1/messages", "alice", "project-a"),
            json=body,
        )
    assert response.status_code == 200, response.text
    forwarded_blocks = forwarded[0]["messages"][0]["content"]
    assert forwarded_blocks[0]["text"] == quote
    assert forwarded_blocks[1]["text"] == f"question\n\n{memory_context}"

    snapshot = trackers[-1].get_last_forwarded_messages()
    blocks = snapshot[0]["content"]
    assert blocks[0]["text"] == quote
    assert blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert blocks[1]["text"] == "question"


class _RewriteUncachedQuestionBlockOnPreSend:
    """Rewrite the injected question block, keeping its appended memory suffix."""

    def on_pipeline_event(self, event: Any) -> Any:
        from headroom.pipeline import PipelineStage

        if event.stage is PipelineStage.PRE_SEND and event.messages:
            for message in reversed(event.messages):
                if not isinstance(message, dict):
                    continue
                content = message.get("content")
                if not isinstance(content, list):
                    continue
                for block in content:
                    if not isinstance(block, dict) or "cache_control" in block:
                        continue
                    text = block.get("text")
                    if isinstance(text, str) and text.startswith("question\n\n"):
                        block["text"] = "rewritten prompt" + text[len("question") :]
                        return event
        return event


@pytest.mark.asyncio
async def test_anthropic_rewritten_target_skips_replay_snapshot(tmp_path: Any) -> None:
    from headroom.memory.storage_router import RequestContext

    app = create_app(_config(tmp_path, mode="token", cache_enabled=False, optimize=False))
    proxy = app.state.proxy
    _install_memory_stub(proxy)
    trackers = _spy_trackers(proxy)
    proxy.pipeline_extensions.add(_RewriteUncachedQuestionBlockOnPreSend())
    forwarded: list[dict[str, Any]] = []

    async def _fake_retry(method, url, headers, req_body, stream=False, **kwargs):  # noqa: ANN001
        forwarded.append(copy.deepcopy(req_body))
        return _anthropic_reply("same answer")

    proxy._retry_request = _fake_retry
    memory_context = await proxy.memory_handler.search_and_format_context(
        "alice",
        [{"role": "user", "content": "question"}],
        request_context=RequestContext(
            headers={"x-headroom-project-id": "project-a"},
            system_prompt="",
            base_user_id="alice",
            project_root_override=None,
        ),
    )
    assert memory_context
    quote = f"question\n\n{memory_context}"
    body = {
        "model": "claude-haiku-4-5",
        "max_tokens": 64,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": quote,
                        "cache_control": {"type": "ephemeral"},
                    },
                    {"type": "text", "text": "question"},
                ],
            }
        ],
    }
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 12345))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        response = await client.post(
            "/v1/messages",
            headers=_headers("/v1/messages", "alice", "project-a"),
            json=body,
        )
    assert response.status_code == 200, response.text
    forwarded_blocks = forwarded[0]["messages"][0]["content"]
    assert forwarded_blocks[0]["text"] == quote
    assert forwarded_blocks[1]["text"] == f"rewritten prompt\n\n{memory_context}"

    snapshot = trackers[-1].get_last_forwarded_messages()
    assert snapshot == []


class _SwapQuestionAndQuoteBlocksOnPreSend:
    """Swap the injected question block with a client quote block."""

    def on_pipeline_event(self, event: Any) -> Any:
        from headroom.pipeline import PipelineStage

        if event.stage is PipelineStage.PRE_SEND and event.messages:
            for message in reversed(event.messages):
                if not isinstance(message, dict):
                    continue
                content = message.get("content")
                if isinstance(content, list) and len(content) >= 2:
                    content[0], content[1] = content[1], content[0]
                    break
        return event


@pytest.mark.asyncio
async def test_anthropic_swapped_quote_block_skips_replay_snapshot(tmp_path: Any) -> None:
    from headroom.memory.storage_router import RequestContext

    app = create_app(_config(tmp_path, mode="token", cache_enabled=False, optimize=False))
    proxy = app.state.proxy
    _install_memory_stub(proxy)
    trackers = _spy_trackers(proxy)
    proxy.pipeline_extensions.add(_SwapQuestionAndQuoteBlocksOnPreSend())
    forwarded: list[dict[str, Any]] = []

    async def _fake_retry(method, url, headers, req_body, stream=False, **kwargs):  # noqa: ANN001
        forwarded.append(copy.deepcopy(req_body))
        return _anthropic_reply("same answer")

    proxy._retry_request = _fake_retry
    memory_context = await proxy.memory_handler.search_and_format_context(
        "alice",
        [{"role": "user", "content": "Question"}],
        request_context=RequestContext(
            headers={"x-headroom-project-id": "project-a"},
            system_prompt="",
            base_user_id="alice",
            project_root_override=None,
        ),
    )
    assert memory_context
    quote = f"Quoted note\n\n{memory_context}"
    body = {
        "model": "claude-haiku-4-5",
        "max_tokens": 64,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": quote,
                        "cache_control": {"type": "ephemeral"},
                    },
                    {"type": "text", "text": "Question"},
                ],
            }
        ],
    }
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 12345))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        response = await client.post(
            "/v1/messages",
            headers=_headers("/v1/messages", "alice", "project-a"),
            json=body,
        )
    assert response.status_code == 200, response.text
    forwarded_blocks = forwarded[0]["messages"][0]["content"]
    assert forwarded_blocks[0]["text"] == f"Question\n\n{memory_context}"
    assert forwarded_blocks[1]["text"] == quote
    assert trackers[-1].get_last_forwarded_messages() == []


@pytest.mark.asyncio
async def test_anthropic_expansion_before_injection_keeps_client_quote(tmp_path: Any) -> None:
    """Removing an expansion block must not shift the injection onto a client quote."""
    from headroom.memory.storage_router import RequestContext

    app = create_app(_config(tmp_path, mode="token", cache_enabled=False, optimize=False))
    proxy = app.state.proxy
    _install_memory_stub(proxy)
    trackers = _spy_trackers(proxy)
    forwarded: list[dict[str, Any]] = []
    _install_proactive_expansion_stub(proxy)

    async def _fake_retry(method, url, headers, req_body, stream=False, **kwargs):  # noqa: ANN001
        forwarded.append(copy.deepcopy(req_body))
        return _anthropic_reply("same answer")

    proxy._retry_request = _fake_retry
    memory_context = await proxy.memory_handler.search_and_format_context(
        "alice",
        [{"role": "user", "content": "question"}],
        request_context=RequestContext(
            headers={"x-headroom-project-id": "project-a"},
            system_prompt="",
            base_user_id="alice",
            project_root_override=None,
        ),
    )
    assert memory_context
    quote = f"question\n\n{memory_context}"
    body = {
        "model": "claude-haiku-4-5",
        "max_tokens": 64,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "cached prefix",
                        "cache_control": {"type": "ephemeral"},
                    },
                    {"type": "text", "text": "question"},
                    {"type": "text", "text": quote},
                ],
            }
        ],
    }
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 12345))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        response = await client.post(
            "/v1/messages",
            headers=_headers("/v1/messages", "alice", "project-a"),
            json=body,
        )
    assert response.status_code == 200, response.text
    forwarded_blocks = forwarded[0]["messages"][0]["content"]
    assert forwarded_blocks[0]["text"] == "cached prefix"
    assert "headroom_proactive_expansion" in forwarded_blocks[1]["text"]
    assert forwarded_blocks[2]["text"] == f"question\n\n{memory_context}"
    assert forwarded_blocks[3]["text"] == quote

    snapshot = trackers[-1].get_last_forwarded_messages()
    blocks = snapshot[0]["content"]
    assert blocks == [
        {
            "type": "text",
            "text": "cached prefix",
            "cache_control": {"type": "ephemeral"},
        },
        {"type": "text", "text": "question"},
        {"type": "text", "text": quote},
    ]


@pytest.mark.asyncio
async def test_anthropic_streaming_expansion_before_injection_keeps_client_quote(
    tmp_path: Any,
) -> None:
    from headroom.memory.storage_router import RequestContext

    app = create_app(_config(tmp_path, mode="token", cache_enabled=False, optimize=False))
    proxy = app.state.proxy
    _install_memory_stub(proxy)
    _install_proactive_expansion_stub(proxy)
    trackers = _spy_trackers(proxy)
    upstream = _CapturingSSETransport(ANTHROPIC_SSE)
    proxy.http_client = httpx.AsyncClient(transport=upstream)
    proxy.http_client_h1 = proxy.http_client

    memory_context = await proxy.memory_handler.search_and_format_context(
        "alice",
        [{"role": "user", "content": "question"}],
        request_context=RequestContext(
            headers={"x-headroom-project-id": "project-a"},
            system_prompt="",
            base_user_id="alice",
            project_root_override=None,
        ),
    )
    assert memory_context
    quote = f"question\n\n{memory_context}"
    original_blocks = [
        {
            "type": "text",
            "text": "cached prefix",
            "cache_control": {"type": "ephemeral"},
        },
        {"type": "text", "text": "question"},
        {"type": "text", "text": quote},
    ]
    body = {
        "model": "claude-haiku-4-5",
        "max_tokens": 64,
        "stream": True,
        "messages": [{"role": "user", "content": original_blocks}],
    }
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 12345))
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            async with client.stream(
                "POST",
                "/v1/messages",
                headers=_headers("/v1/messages", "alice", "project-a"),
                json=body,
            ) as response:
                await response.aread()
                assert response.status_code == 200
    finally:
        await proxy.http_client.aclose()

    forwarded_blocks = upstream.bodies[0]["messages"][0]["content"]
    assert forwarded_blocks[0]["text"] == "cached prefix"
    assert "headroom_proactive_expansion" in forwarded_blocks[1]["text"]
    assert forwarded_blocks[2]["text"] == f"question\n\n{memory_context}"
    assert forwarded_blocks[3]["text"] == quote

    snapshot = trackers[-1].get_last_forwarded_messages()
    assert snapshot[0]["content"] == original_blocks


@pytest.mark.asyncio
async def test_anthropic_repeated_prompt_reinjects_memory_after_full_message_cache(
    tmp_path: Any,
) -> None:
    app = create_app(_config(tmp_path, mode="token", cache_enabled=False, optimize=False))
    proxy = app.state.proxy
    _install_memory_stub(proxy)
    trackers = _spy_trackers(proxy)
    forwarded: list[dict[str, Any]] = []

    async def _fake_retry(method, url, headers, req_body, stream=False, **kwargs):  # noqa: ANN001
        forwarded.append(copy.deepcopy(req_body))
        return _anthropic_cache_write_reply("same answer", 10000)

    proxy._retry_request = _fake_retry
    body = {
        "model": "claude-haiku-4-5",
        "max_tokens": 64,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "question"},
                    {
                        "type": "text",
                        "text": "tail",
                        "cache_control": {"type": "ephemeral"},
                    },
                ],
            }
        ],
    }
    marker = _memory_marker("alice", "project-a")
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 12345))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        first = await client.post(
            "/v1/messages", headers=_headers("/v1/messages", "alice", "project-a"), json=body
        )
        assert first.status_code == 200, first.text
        assert trackers[-1].get_frozen_message_count() == 0
        second = await client.post(
            "/v1/messages", headers=_headers("/v1/messages", "alice", "project-a"), json=body
        )
        assert second.status_code == 200, second.text

    assert marker in json.dumps(forwarded[0])
    assert marker in json.dumps(forwarded[1])


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streaming"])
async def test_signed_thinking_wire_fallback_refreshes_tracker(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
) -> None:
    monkeypatch.setenv("HEADROOM_THINKING_PRESERVING_MUTATIONS", "0")
    app = create_app(_config(tmp_path, mode="token", cache_enabled=False, optimize=False))
    proxy = app.state.proxy
    _install_memory_stub(proxy)
    trackers = _spy_trackers(proxy)
    sent_bodies: list[dict[str, Any]] = []
    if stream:
        upstream = _CapturingSSETransport(ANTHROPIC_SSE)
        proxy.http_client = httpx.AsyncClient(transport=upstream)
        proxy.http_client_h1 = proxy.http_client

        def _sent() -> dict[str, Any]:
            return upstream.bodies[0]
    else:

        async def _fake_retry(method, url, headers, req_body, stream=False, **kwargs):  # noqa: ANN001
            sent_bodies.append(copy.deepcopy(req_body))
            return _anthropic_reply("same answer")

        proxy._retry_request = _fake_retry

        def _sent() -> dict[str, Any]:
            return sent_bodies[0]

    body = {
        "model": "claude-opus-5",
        "max_tokens": 64,
        "stream": stream,
        "messages": [
            {"role": "user", "content": "What is my secret?"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "private", "signature": "sig123"},
                    {"type": "text", "text": "Working."},
                ],
            },
            {"role": "user", "content": "Continue."},
        ],
    }
    marker = _memory_marker("alice", "project-a")
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 12345))
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            if stream:
                async with client.stream(
                    "POST",
                    "/v1/messages",
                    headers=_headers("/v1/messages", "alice", "project-a"),
                    json=body,
                ) as response:
                    await response.aread()
                    assert response.status_code == 200
            else:
                response = await client.post(
                    "/v1/messages",
                    headers=_headers("/v1/messages", "alice", "project-a"),
                    json=body,
                )
                assert response.status_code == 200, response.text
    finally:
        if stream:
            await proxy.http_client.aclose()

    assert marker not in json.dumps(_sent())
    snapshot = trackers[-1].get_last_forwarded_messages()
    assert snapshot[: len(body["messages"])] == body["messages"]
    assert len(snapshot) > len(body["messages"])


class _Cut(dict[str, int]):
    """Cache counters of a stream that breaks right after reporting them."""


_PLAIN_REPLY = {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}


async def _fork_requests(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    script: list[tuple[list[dict[str, Any]], Any]],
) -> list[dict[str, Any]]:
    """Send each scripted history through the proxy; what each request resumed and sent.

    The upstream answers with the given cache counters, refuses with the given
    status, raises, or breaks off after reporting a ``_Cut``'s counters.
    """
    from headroom.backends.base import BackendResponse, StreamEvent

    answers = iter([answer for _, answer in script])
    sent: list[Any] = []

    def answer(body: Any) -> dict[str, int] | int:
        sent.append(copy.deepcopy(body["messages"]))
        reply = next(answers)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, int):
            return reply
        return type(reply)({"input_tokens": 20, "output_tokens": 2, **reply})

    def events(reply: dict[str, int]) -> list[dict[str, Any]]:
        return _usage_events(dict(reply))[: 1 if isinstance(reply, _Cut) else None]

    def payload(reply: dict[str, int] | int) -> dict[str, Any]:
        if isinstance(reply, int):
            return _error("invalid_request_error" if reply < 500 else "api_error")
        return {**_anthropic_reply("ok").json(), "usage": reply}

    class _Backend:
        name = "bedrock"

        def map_model_id(self, model: str) -> str:
            return model

        def supports_model(self, model: str) -> bool:
            return True

        async def send_message(self, body: Any, headers: Any) -> BackendResponse:
            reply = answer(body)
            if isinstance(reply, int):
                return BackendResponse(body=payload(reply), status_code=reply, error="refused")
            return BackendResponse(body=payload(reply))

        async def stream_message(self, body: Any, headers: Any) -> Any:
            reply = answer(body)
            for event in [payload(reply)] if isinstance(reply, int) else events(reply):
                yield StreamEvent(event_type=event["type"], data=event)

    async def upstream(request: httpx.Request) -> httpx.Response:
        reply = answer(json.loads(await request.aread()))
        if isinstance(reply, int):
            return httpx.Response(reply, json=payload(reply))
        return _sse_reply(*events(reply))

    async def retry(method, url, headers, req_body, stream=False, **kwargs):  # noqa: ANN001
        reply = answer(req_body)
        return httpx.Response(reply if isinstance(reply, int) else 200, json=payload(reply))

    config = _config(tmp_path, cache_enabled=False, optimize=True)
    config.memory_inject_context = False
    config.retry_enabled, config.retry_max_attempts = False, 1
    if route.startswith("backend"):
        monkeypatch.setattr("headroom.proxy.server.AnyLLMBackend", lambda *a, **k: _Backend())
        config.backend, config.anyllm_provider = "anyllm", "anthropic"
    app = create_app(config)
    proxy = app.state.proxy
    trackers = _spy_trackers(proxy)
    proxy._retry_request = retry
    proxy.http_client = proxy.http_client_h1 = httpx.AsyncClient(
        transport=httpx.MockTransport(upstream)
    )
    seen: list[dict[str, Any]] = []
    real_apply = proxy.anthropic_pipeline.apply

    def apply(*args: Any, **kwargs: Any) -> Any:
        seen.append(
            {
                "cold": kwargs.get("cache_cold"),
                "frozen": kwargs["frozen_message_count"],
                "resumed": trackers[-1].get_last_forwarded_messages(),
            }
        )
        return real_apply(*args, **kwargs)

    proxy.anthropic_pipeline.apply = apply
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 12345))
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            for messages, _ in script:
                await client.post(
                    "/v1/messages",
                    headers=_headers("/v1/messages", "alice", "project-a"),
                    json={
                        **ANTHROPIC_BODY,
                        "messages": messages,
                        "stream": route.endswith("stream"),
                    },
                )
    finally:
        await proxy.http_client.aclose()
    assert len(seen) == len(sent) == len(script)
    assert len({id(tracker) for tracker in trackers}) == 1
    return [{**request, "sent": body} for request, body in zip(seen, sent, strict=True)]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["json", "stream", "backend-json", "backend-stream"])
@pytest.mark.parametrize(
    ("parent", "sibling", "failure"),
    [
        (_CACHE_WRITE, _CACHE_ZERO, 400),
        (_CACHE_ZERO, _CACHE_WRITE, 400),
        (_CACHE_WRITE, None, 400),
        (_CACHE_ZERO, None, 400),
        (_CACHE_WRITE, _CACHE_ZERO, 500),
        (_CACHE_WRITE, _CACHE_ZERO, httpx.ConnectError("refused")),
    ],
    ids=[
        "warm-parent-cold-sibling",
        "cold-parent-warm-sibling",
        "warm-parent-alone",
        "cold-parent-alone",
        "server-error",
        "no-connection",
    ],
)
async def test_a_retry_after_a_rejection_resumes_what_the_rejected_request_did(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    parent: dict[str, int],
    sibling: dict[str, int] | None,
    failure: int | Exception,
) -> None:
    """Two forks leave one parent. One is refused twice while the other advances:
    each retry continues from the parent, not from the sibling's last response."""
    base = [{"role": "user", "content": "hello " * 400}]
    fork = [*base, _PLAIN_REPLY, {"role": "user", "content": "fork"}]
    other = [*base, _PLAIN_REPLY, {"role": "user", "content": "other"}]
    script: list[Any] = [(base, parent), (fork, failure)]
    if sibling is not None:
        script.append((other, sibling))
    script.append((fork, failure))
    if sibling is not None:
        script.append(([*other, _PLAIN_REPLY, {"role": "user", "content": "more"}], sibling))
    script.append((fork, _CACHE_WRITE))

    seen = await _fork_requests(tmp_path, monkeypatch, route, script)

    first, *retries = [
        request for (messages, _), request in zip(script, seen, strict=True) if messages is fork
    ]
    assert first["cold"] is (parent is _CACHE_ZERO)
    assert (first["frozen"] > 0) is (parent is _CACHE_WRITE)
    assert first["resumed"] == [*base, _PLAIN_REPLY]
    assert retries == [first, first]
    if sibling is not None:
        advanced = seen[4]
        assert advanced["cold"] is (sibling is _CACHE_ZERO)
        assert (advanced["frozen"] > 0) is (sibling is _CACHE_WRITE)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["stream", "backend-stream"])
async def test_a_stream_that_broke_after_using_the_cache_is_not_known_cold(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    """Turn 1 cached nothing; turn 2 writes the cache and breaks off. Its retry is not cold."""
    base = [{"role": "user", "content": "hello " * 400}]
    second = [*base, _PLAIN_REPLY, {"role": "user", "content": "more"}]
    script = [(base, _CACHE_ZERO), (second, _Cut(_CACHE_WRITE)), (second, _CACHE_WRITE)]
    seen = await _fork_requests(tmp_path, monkeypatch, route, script)
    assert [request["cold"] for request in seen[1:]] == [True, False]
