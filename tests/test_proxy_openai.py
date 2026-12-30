"""Responses tool-search deferral is skipped for harnesses that cannot run it (GH #2660)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from starlette.datastructures import Headers

from headroom.proxy.auth_mode import classify_client
from headroom.proxy.handlers.openai import OpenAIHandlerMixin
from headroom.proxy.helpers import (
    inject_tool_search_deferral_openai,
    openai_tool_search_client_supported,
)

TOOL_SEARCH_MODEL = "gpt-5.5"


def _tool_payload() -> list[dict[str, object]]:
    """Six core coding tools plus ten non-core ones, over the injection minimum."""
    names = ["bash", "read", "write", "edit", "grep", "glob"]
    names += [f"slack_{index}" for index in range(10)]
    return [
        {"type": "function", "name": name, "parameters": {"type": "object", "properties": {}}}
        for name in names
    ]


@pytest.mark.parametrize(
    ("headers", "expected_client", "supported"),
    [
        ({"user-agent": "opencode/0.4.2"}, "opencode", False),
        ({"x-client": "opencode"}, "opencode", False),
        ({"user-agent": "codex-cli/1.2.3"}, "codex", False),
        ({"user-agent": "claude-code/2.0"}, "claude-code", True),
        ({"user-agent": "cursor/1.0"}, "cursor", True),
        ({}, None, True),
        ({"user-agent": "some-unknown-sdk/1.0"}, None, True),
        # CLIENT_UA_MAP matches by substring, so a wrapper that embeds the
        # opencode UA is classified as opencode and excluded with it.
        ({"user-agent": "acme-wrapper opencode/1.0"}, "opencode", False),
    ],
)
def test_only_the_reported_harness_is_excluded(
    headers: dict[str, str], expected_client: str | None, supported: bool
) -> None:
    """The exclusion keys on the client name the proxy already resolves."""
    assert classify_client(headers) == expected_client
    assert openai_tool_search_client_supported(classify_client(headers)) is supported


def test_a_similar_client_name_does_not_match() -> None:
    """The exclusion set is exact membership on the resolved client name.

    Substring matching happens upstream in ``CLIENT_UA_MAP``; this pins that the
    set itself does not widen a name that already classified.
    """
    assert openai_tool_search_client_supported("opencode-fork") is True
    assert openai_tool_search_client_supported("open") is True
    assert openai_tool_search_client_supported("opencode") is False


def test_request_headers_decide_the_outbound_tools_payload() -> None:
    """End of the route: real request headers in, final Responses tools out.

    This is the symptom the issue reports. An opencode request must not find an
    injected ``{"type": "tool_search"}`` tool it cannot execute, and every other
    client must still get the deferral it got before.
    """
    tools = _tool_payload()

    opencode = Headers({"user-agent": "opencode/0.4.2", "content-type": "application/json"})
    forwarded = inject_tool_search_deferral_openai(
        tools,
        TOOL_SEARCH_MODEL,
        client=classify_client(opencode),
    )
    assert forwarded is tools
    assert not any(tool.get("type") == "tool_search" for tool in forwarded)
    assert not any(tool.get("defer_loading") for tool in forwarded)

    codex = Headers({"user-agent": "codex-cli/1.2.3", "content-type": "application/json"})
    forwarded = inject_tool_search_deferral_openai(
        tools,
        TOOL_SEARCH_MODEL,
        client=classify_client(codex),
    )
    assert forwarded is tools
    assert not any(tool.get("type") == "tool_search" for tool in forwarded)
    assert not any(tool.get("defer_loading") for tool in tools)


def test_websocket_and_http_header_shapes_classify_alike() -> None:
    """The WebSocket path builds a plain dict from the same multidict."""
    multidict = Headers({"user-agent": "opencode/0.4.2"})

    assert classify_client(multidict) == "opencode"
    assert classify_client(dict(multidict)) == "opencode"


def test_native_responses_compressor_scopes_the_exclusion_per_call() -> None:
    """The flag rides one request; a later request is unaffected by an earlier one."""
    seen: list[dict[str, object]] = []
    handler = object.__new__(OpenAIHandlerMixin)

    async def _run_compression(fn, *, timeout):  # noqa: ANN001, ANN202
        return fn()

    def _compress(payload, *, model, request_id, **kwargs):  # noqa: ANN001, ANN202
        seen.append(kwargs)
        return (payload, False, 0, [], "no-op", 0, 0, 0, {})

    handler._run_compression_in_executor = _run_compression
    handler._compress_openai_responses_payload = _compress

    async def _run() -> None:
        await handler._compress_openai_responses_payload_in_executor(
            {"input": "hello"},
            model=TOOL_SEARCH_MODEL,
            request_id="req-opencode",
            client="opencode",
        )
        await handler._compress_openai_responses_payload_in_executor(
            {"input": "hello"},
            model=TOOL_SEARCH_MODEL,
            request_id="req-codex",
        )

    asyncio.run(_run())

    assert [
        {key: value for key, value in call.items() if key not in {"timing", "deadline_started_at"}}
        for call in seen
    ] == [
        {"client": "opencode"},
        {"client": None},
    ]


def test_supported_clients_send_no_extra_compressor_argument() -> None:
    """A compressor override written before this change keeps its exact signature."""
    calls: list[str] = []
    handler = object.__new__(OpenAIHandlerMixin)

    async def _run_compression(fn, *, timeout):  # noqa: ANN001, ANN202
        return fn()

    def _narrow_compress(payload, *, model, request_id, timing=None):  # noqa: ANN001, ANN202
        calls.append(request_id)
        return (payload, False, 0, [], "no-op", 0, 0, 0, {})

    handler._run_compression_in_executor = _run_compression
    handler._compress_openai_responses_payload = _narrow_compress

    asyncio.run(
        handler._compress_openai_responses_payload_in_executor(
            {"input": "hello"},
            model=TOOL_SEARCH_MODEL,
            request_id="req-codex",
        )
    )

    assert calls == ["req-codex"]


def test_a_narrow_compressor_override_still_works_for_an_excluded_client() -> None:
    """The retry drops the optional keywords rather than failing the request."""
    calls: list[str] = []
    handler = object.__new__(OpenAIHandlerMixin)

    async def _run_compression(fn, *, timeout):  # noqa: ANN001, ANN202
        return fn()

    def _narrow_compress(payload, *, model, request_id):  # noqa: ANN001, ANN202
        calls.append(request_id)
        return (payload, False, 0, [], "no-op", 0, 0, 0, {})

    handler._run_compression_in_executor = _run_compression
    handler._compress_openai_responses_payload = _narrow_compress

    asyncio.run(
        handler._compress_openai_responses_payload_in_executor(
            {"input": "hello"},
            model=TOOL_SEARCH_MODEL,
            request_id="req-opencode",
            client="opencode",
        )
    )

    assert calls == ["req-opencode"]


def test_native_responses_compressor_reraises_internal_type_error() -> None:
    """An internal compressor TypeError is propagated without a signature retry."""
    calls = 0
    handler = object.__new__(OpenAIHandlerMixin)
    sentinel = TypeError("internal compressor failure")

    async def _run_compression(fn, *, timeout):  # noqa: ANN001, ANN202
        return fn()

    def _compress(payload, *, model, request_id, client, timing=None):  # noqa: ANN001, ANN202
        nonlocal calls
        calls += 1
        raise sentinel

    handler._run_compression_in_executor = _run_compression
    handler._compress_openai_responses_payload = _compress

    with pytest.raises(TypeError) as exc_info:
        asyncio.run(
            handler._compress_openai_responses_payload_in_executor(
                {"input": "hello"},
                model=TOOL_SEARCH_MODEL,
                request_id="req-opencode",
                client="opencode",
            )
        )

    assert exc_info.value is sentinel
    assert calls == 1


class _ResponsesRequest:
    method = "POST"
    url = SimpleNamespace(path="/custom/v1/responses", query="")

    def __init__(self, headers: dict[str, str]) -> None:
        self.headers = headers

    async def body(self) -> bytes:
        return json.dumps({"model": TOOL_SEARCH_MODEL, "input": "hello"}).encode()


class _UpstreamClient:
    async def request(self, **kwargs):  # noqa: ANN001, ANN201
        request = httpx.Request(kwargs["method"], kwargs["url"])
        return httpx.Response(200, request=request, json={"ok": True})


def _passthrough_handler(seen: list[dict[str, object]]) -> OpenAIHandlerMixin:
    handler = object.__new__(OpenAIHandlerMixin)
    handler.config = SimpleNamespace(
        optimize=True,
        compress_passthrough=True,
        openai_extra_headers=None,
    )
    handler.http_client = _UpstreamClient()
    handler.http_client_h1 = None

    async def _next_request_id() -> str:
        return "req-test"

    async def _compress(payload, *, model, request_id, **kwargs):  # noqa: ANN001, ANN202
        seen.append(kwargs)
        return (payload, False, 0, [], "no-op", 0, len(json.dumps(payload)), 0, {})

    handler._next_request_id = _next_request_id
    handler._compress_openai_responses_payload_in_executor = _compress
    return handler


def test_custom_base_path_excludes_the_reported_harness() -> None:
    seen: list[dict[str, object]] = []

    asyncio.run(
        _passthrough_handler(seen).handle_passthrough(
            _ResponsesRequest({"user-agent": "opencode/0.4.2", "content-type": "application/json"}),
            "https://api.example.com",
        )
    )

    assert seen == [{"client": "opencode"}]


def test_custom_base_path_leaves_other_clients_alone() -> None:
    seen: list[dict[str, object]] = []

    asyncio.run(
        _passthrough_handler(seen).handle_passthrough(
            _ResponsesRequest(
                {"user-agent": "codex-cli/1.2.3", "content-type": "application/json"}
            ),
            "https://api.example.com",
        )
    )

    assert seen == [{"client": "codex"}]


# --- production route: the native /v1/responses handler -----------------------

_OPENAI_OK_RESPONSE = {
    "id": "resp_test",
    "object": "response",
    "status": "completed",
    "model": TOOL_SEARCH_MODEL,
    "output": [],
    "usage": {"input_tokens": 10, "output_tokens": 2},
}


class _NativeCapturingTransport(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self.call_count = 0
        self.bodies: list[bytes] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.call_count += 1
        self.bodies.append(b"".join([chunk async for chunk in request.stream]))
        return httpx.Response(200, json=_OPENAI_OK_RESPONSE)


def _native_responses_client():  # noqa: ANN202
    """Boot the real app and observe what the Responses compressor is handed.

    The transport and the spy are installed after the lifespan runs, because
    startup builds the proxy's HTTP clients.
    """
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from headroom.proxy.server import ProxyConfig, create_app

    config = ProxyConfig(
        optimize=True,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        ccr_inject_tool=False,
        ccr_handle_responses=False,
        ccr_context_tracking=False,
        image_optimize=False,
    )
    app = create_app(config)
    seen: list[dict[str, object]] = []

    # Loopback client so the proxy-token middleware treats this as a local call.
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as client:
        proxy = app.state.proxy
        transport = _NativeCapturingTransport()
        proxy.http_client = httpx.AsyncClient(transport=transport)
        proxy.http_client_h1 = httpx.AsyncClient(transport=transport)

        original = proxy._compress_openai_responses_payload_in_executor

        async def _spy(payload, **kwargs):  # noqa: ANN001, ANN202
            seen.append({k: v for k, v in kwargs.items() if k not in {"model", "request_id"}})
            return await original(payload, **kwargs)

        proxy._compress_openai_responses_payload_in_executor = _spy
        yield client, seen, transport


def _responses_body() -> dict[str, object]:
    return {"model": TOOL_SEARCH_MODEL, "input": "hello", "tools": _tool_payload()}


@pytest.mark.parametrize(
    ("user_agent", "expected"),
    [
        # No conversation id in the body or headers: hooks get no conversation.
        (
            "opencode/0.4.2",
            {"client": "opencode", "conversation": None, "keep_tool_schemas": False},
        ),
        (
            "codex-cli/1.2.3",
            {"client": "codex", "conversation": None, "keep_tool_schemas": True},
        ),
    ],
)
def test_native_responses_route_carries_the_client_decision(
    user_agent: str, expected: dict[str, object]
) -> None:
    """Drives POST /v1/responses on the real app, not a handler method in isolation.

    Deleting the kwargs splat at the native call site leaves every other test in
    this file green; this one fails.
    """
    from headroom.proxy.output_savings import conversation_key_from_body

    # No session header and no previous response: the holdout key is the body's.
    expected = {**expected, "output_arm_key": conversation_key_from_body(_responses_body())}
    for client, seen, transport in _native_responses_client():
        response = client.post(
            "/v1/responses",
            headers={
                "content-type": "application/json",
                "authorization": "Bearer sk-test-0000000000000000000000000000000000000000000",
                "user-agent": user_agent,
            },
            json=_responses_body(),
        )

        assert transport.call_count == 1, response.text
        assert response.status_code == 200, response.text
        assert seen, "the Responses compressor was never reached"
        excluded = {"timing", "savings_tags", "token_counter", "adds_retrieval_tool"}
        assert {k: v for k, v in seen[0].items() if k not in excluded} == expected
        # The route tells the compressor when it will add headroom_retrieve.
        assert callable(seen[0]["adds_retrieval_tool"])
        # The compressor counts with the handler's counter (#5037): the same
        # ruler the handler uses for this model, not a second lookup.
        from headroom.tokenizers import get_tokenizer

        counter = seen[0]["token_counter"]
        assert counter is not None
        sample = [{"role": "user", "content": "hello world " * 20}]
        handler_counter = get_tokenizer(TOOL_SEARCH_MODEL)
        assert counter.count_messages(sample) == handler_counter.count_messages(sample)


# --- production route: the Codex WebSocket handler ---------------------------


@pytest.mark.parametrize(
    ("user_agent", "expected"),
    [
        ("opencode/0.4.2", {"client": "opencode"}),
        ("codex-cli/1.2.3", {"client": "codex", "keep_tool_schemas": True}),
    ],
)
def test_websocket_route_carries_the_client_decision(
    user_agent: str, expected: dict[str, object]
) -> None:
    """The WS frame path resolves the client the same way the HTTP path does.

    Reuses the repo's existing Codex WS harness so the real
    ``handle_openai_responses_ws`` ingress runs, rather than asserting the
    wiring structurally.
    """
    import sys
    from unittest.mock import patch

    from tests.test_openai_codex_ws_lifecycle import (
        _DummyOpenAIHandler,
        _FakeUpstream,
        _FakeWebSocket,
        _first_frame,
        _make_fake_websockets_module,
    )

    upstream = _FakeUpstream(
        [
            json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
            json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
        ]
    )
    client_ws = _FakeWebSocket(
        frames=[_first_frame()],
        headers={"authorization": "Bearer test", "user-agent": user_agent},
    )
    handler = _DummyOpenAIHandler()
    handler.config.optimize = True

    seen: list[dict[str, object]] = []

    def _compress(payload, *, model, request_id, **kwargs):  # noqa: ANN001, ANN202
        seen.append(kwargs)
        return (payload, False, 0, [], "router_no_compression", 10, 10)

    handler._compress_openai_responses_payload = _compress

    with patch.dict(sys.modules, {"websockets": _make_fake_websockets_module(upstream)}):
        asyncio.run(handler.handle_openai_responses_ws(client_ws))

    assert seen, "the Responses compressor was never reached on the WS path"
    assert {
        k: v
        for k, v in seen[0].items()
        if k not in {"timing", "deadline_started_at", "savings_tags"}
    } == expected


# --- Codex tool schemas: identified Codex only, not every stamped caller ------

_VERBOSE_TOOLS: list[dict[str, object]] = [
    {
        "type": "function",
        "name": "shell",
        "description": " ".join(["Runs a shell command in the workspace.\n"] * 30),
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
    }
]

# Headers captured from Codex CLI 0.167.0 (`codex exec`, the TUI, and the
# CODEX_INTERNAL_ORIGINATOR_OVERRIDE value Codex Desktop runs it with). None of
# these User-Agents is in CLIENT_UA_MAP, so the middleware stamps them all.
_IDENTITY_CASES = [
    # A generic SDK is stamped codex by path, but it is not Codex.
    pytest.param({"user-agent": "OpenAI/Python 2.8.1"}, False, id="stamped-generic-sdk"),
    pytest.param(
        {
            "user-agent": "codex_exec/0.167.0 (Mac OS 27.2.0; arm64) unknown (codex_exec; 0.167.0)",
            "originator": "codex_exec",
        },
        True,
        id="codex-exec",
    ),
    pytest.param(
        {
            "user-agent": "codex-tui/0.167.0 (Mac OS 27.2.0; arm64) unknown (codex-tui; 0.167.0)",
            "originator": "codex-tui",
        },
        True,
        id="codex-tui",
    ),
    pytest.param(
        {
            "user-agent": "Codex Desktop/0.167.0 (Mac OS 27.2.0; arm64) unknown",
            "originator": "Codex Desktop",
        },
        True,
        id="codex-desktop",
    ),
    pytest.param({"x-client": "codex"}, True, id="explicit-x-client"),
]


@pytest.mark.parametrize(("headers", "kept"), _IDENTITY_CASES)
def test_native_responses_route_keeps_tool_schemas_only_for_identified_codex(
    headers: dict[str, str], kept: bool
) -> None:
    """Through the real middleware stamp: what reaches upstream, not a kwarg."""
    for client, _seen, transport in _native_responses_client():
        response = client.post(
            "/v1/responses",
            headers={
                "content-type": "application/json",
                "authorization": "Bearer sk-test-0000000000000000000000000000000000000000000",
                **headers,
            },
            json={"model": TOOL_SEARCH_MODEL, "input": "hello", "tools": _VERBOSE_TOOLS},
        )

        assert response.status_code == 200, response.text
        forwarded = json.loads(transport.bodies[0])["tools"]
        assert (forwarded == _VERBOSE_TOOLS) is kept


@pytest.mark.parametrize(("headers", "kept"), _IDENTITY_CASES)
def test_websocket_route_keeps_tool_schemas_only_for_identified_codex(
    headers: dict[str, str], kept: bool
) -> None:
    """The WS handler applies the same stamp; check the frame sent upstream."""
    import sys
    from unittest.mock import patch

    from headroom.transforms.content_router import ContentRouter, ContentRouterConfig
    from tests.test_openai_codex_ws_lifecycle import (
        _DummyOpenAIHandler,
        _FakeUpstream,
        _FakeWebSocket,
        _make_fake_websockets_module,
    )
    from tests.test_openai_responses_context_compaction import _StubPipeline

    upstream = _FakeUpstream(
        [
            json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
            json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
        ]
    )
    frame = {
        "type": "response.create",
        "response": {"model": "gpt-5.4", "input": "hi", "tools": _VERBOSE_TOOLS},
    }
    client_ws = _FakeWebSocket(
        frames=[json.dumps(frame)], headers={"authorization": "Bearer test", **headers}
    )
    handler = _DummyOpenAIHandler()
    handler.config.optimize = True
    handler.openai_pipeline = _StubPipeline(ContentRouter(ContentRouterConfig()))

    with patch.dict(sys.modules, {"websockets": _make_fake_websockets_module(upstream)}):
        asyncio.run(handler.handle_openai_responses_ws(client_ws))

    forwarded = json.loads(upstream.sent[0])
    assert (forwarded["response"]["tools"] == _VERBOSE_TOOLS) is kept


def _ws_forwarded_frames(frames: list[dict[str, object]], headers: dict[str, str]) -> list[dict]:
    """Run frames through ``handle_openai_responses_ws``; return what went upstream."""
    import sys
    from unittest.mock import patch

    from headroom.transforms.content_router import ContentRouter, ContentRouterConfig
    from tests.test_openai_codex_ws_lifecycle import (
        _DummyOpenAIHandler,
        _FakeUpstream,
        _FakeWebSocket,
        _make_fake_websockets_module,
    )
    from tests.test_openai_responses_context_compaction import _StubPipeline

    upstream = _FakeUpstream(
        [
            json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
            json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
        ],
        hold_after_events=True,
    )
    client_ws = _FakeWebSocket(
        frames=[json.dumps(frame) for frame in frames],
        headers={"authorization": "Bearer test", **headers},
    )
    handler = _DummyOpenAIHandler()
    handler.config.optimize = True
    handler.openai_pipeline = _StubPipeline(ContentRouter(ContentRouterConfig()))

    with patch.dict(sys.modules, {"websockets": _make_fake_websockets_module(upstream)}):
        asyncio.run(handler.handle_openai_responses_ws(client_ws))

    return [json.loads(frame) for frame in upstream.sent]


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streaming"])
@pytest.mark.parametrize("store", [{}, {"store": True}], ids=["store-omitted", "store-true"])
def test_chatgpt_auth_forwards_store_false_with_codex_tool_schemas_kept(
    store: dict[str, object], stream: bool
) -> None:
    """ChatGPT rejects a Responses request without store=false. Schema
    compaction used to be the tracked edit that re-serialized the body; with
    Codex schemas kept, the store rewrite must count as an edit itself."""
    for client, _seen, transport in _native_responses_client():
        client.post(
            "/v1/responses",
            headers={
                "content-type": "application/json",
                "authorization": "Bearer chatgpt-session-token",
                "chatgpt-account-id": "acct_test",
                "originator": "codex_exec",
            },
            json={
                "model": TOOL_SEARCH_MODEL,
                "input": "hello",
                "tools": _VERBOSE_TOOLS,
                "stream": stream,
                **store,
            },
        )

        assert transport.call_count == 1
        forwarded = json.loads(transport.bodies[0])
        assert forwarded["store"] is False
        assert forwarded["tools"] == _VERBOSE_TOOLS


# Twelve non-core function tools: enough for the built-in tool-search deferral.
_DEFERRABLE_TOOLS: list[dict[str, object]] = [
    {"type": "function", "name": f"slack_{index}", "parameters": {"type": "object"}}
    for index in range(12)
]

# X-Client sets the general client label (aider is eligible for deferral);
# the Codex originator still identifies the caller as Codex.
_MIXED_IDENTITY_CASES = [
    pytest.param({"x-client": "aider"}, True, id="aider"),
    pytest.param({"x-client": "aider", "originator": "codex_exec"}, False, id="codex-as-aider"),
]


@pytest.mark.parametrize(("headers", "deferred"), _MIXED_IDENTITY_CASES)
def test_native_responses_route_skips_tool_search_for_identified_codex(
    headers: dict[str, str], deferred: bool
) -> None:
    for client, _seen, transport in _native_responses_client():
        response = client.post(
            "/v1/responses",
            headers={
                "content-type": "application/json",
                "authorization": "Bearer sk-test-0000000000000000000000000000000000000000000",
                **headers,
            },
            json={"model": TOOL_SEARCH_MODEL, "input": "hello", "tools": _DEFERRABLE_TOOLS},
        )

        assert response.status_code == 200, response.text
        forwarded = json.loads(transport.bodies[0])["tools"]
        assert ({"type": "tool_search"} in forwarded) is deferred
        assert (forwarded == _DEFERRABLE_TOOLS) is not deferred


@pytest.mark.parametrize(("headers", "deferred"), _MIXED_IDENTITY_CASES)
def test_websocket_route_skips_tool_search_for_identified_codex(
    headers: dict[str, str], deferred: bool
) -> None:
    frame = {
        "type": "response.create",
        "response": {"model": TOOL_SEARCH_MODEL, "input": "hi", "tools": _DEFERRABLE_TOOLS},
    }

    forwarded = _ws_forwarded_frames([frame], headers)[0]["response"]["tools"]

    assert ({"type": "tool_search"} in forwarded) is deferred
    assert (forwarded == _DEFERRABLE_TOOLS) is not deferred


@pytest.mark.parametrize(("headers", "kept"), _IDENTITY_CASES)
def test_websocket_later_frame_additional_tools_keep_schemas_only_for_identified_codex(
    headers: dict[str, str], kept: bool
) -> None:
    """A stateful session's later turn carries its definitions in an
    ``additional_tools`` input item. The fold below makes the frame count as
    rewritten, so the executor rebuilds that carrier before it goes upstream."""
    from headroom.proxy.turn_hooks import clear_turn_hooks, register_turn_hook

    class FoldOutput:
        name = "fold_output"

        def on_request(self, ctx) -> None:  # noqa: ANN001
            for item in ctx.messages:
                if isinstance(item, dict) and isinstance(item.get("output"), str):
                    item["output"] = "folded"

    first = {"type": "response.create", "response": {"model": TOOL_SEARCH_MODEL, "input": "hi"}}
    later = {
        "type": "response.create",
        "response": {
            "model": TOOL_SEARCH_MODEL,
            "previous_response_id": "r_1",
            "input": [
                {"type": "function_call_output", "call_id": "c1", "output": "x " * 300},
                {"type": "additional_tools", "tools": _VERBOSE_TOOLS},
            ],
        },
    }

    clear_turn_hooks()
    register_turn_hook(FoldOutput())
    try:
        forwarded = _ws_forwarded_frames([first, later], headers)[1]["response"]
    finally:
        clear_turn_hooks()

    output, carrier = forwarded["input"]
    assert output["output"] == "folded"
    assert "tools" not in forwarded
    assert carrier["type"] == "additional_tools"
    assert (carrier["tools"] == _VERBOSE_TOOLS) is kept
