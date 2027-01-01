"""A Claude-format request served by an OpenAI model (route advice -> LiteLLMBackend).

Contract pinned here:
- the thinking effort a Claude request asks for reaches OpenAI as
  ``reasoning_effort``, raised to the lowest effort the model takes (GPT-5 Pro
  takes only ``high``); a request that asks for none sends none;
- a forced tool choice reaches OpenAI, even for a model litellm does not know;
- stop sequences and sampling settings the target refuses are left out
  instead of failing the request;
- Anthropic server-side tools (tool search, web search) never reach OpenAI as
  parameterless functions, and Headroom does not inject its own tool-search tool
  into a request that route advice sends to another vendor;
- client-executed built-ins (bash, the text editor) stay, with parameters;
- a tool choice that forces a dropped server tool, or demands a tool when none
  is left, is refused with a 400 instead of naming a function that is not sent;
- a tool-call round trip and a streamed tool call come back in Anthropic shape.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from tests._dotenv import importorskip_no_env_leak

importorskip_no_env_leak("litellm")

import headroom.backends.litellm as litellm_backend  # noqa: E402
from headroom.backends.base import BackendResponse  # noqa: E402
from headroom.backends.litellm import LiteLLMBackend  # noqa: E402
from headroom.proxy.route_advice import BackendResolver, RouteAdvice  # noqa: E402
from headroom.proxy.server import ProxyConfig, create_app  # noqa: E402


def _tool(name: str) -> dict[str, Any]:
    return {
        "name": name,
        "description": f"Tool {name}.",
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
    }


USER_TURN = {"role": "user", "content": "What is the weather in Paris?"}
SERVER_TOOLS = [
    {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"},
    {"type": "web_search_20250305", "name": "web_search"},
]


def _usage() -> SimpleNamespace:
    return SimpleNamespace(prompt_tokens=20, completion_tokens=7)


def _completion(*, content: str | None = None, tool_call: tuple[str, str, str] | None = None):
    tool_calls = None
    if tool_call:
        call_id, name, arguments = tool_call
        tool_calls = [
            SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))
        ]
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    finish = "tool_calls" if tool_call else "stop"
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish)], usage=_usage()
    )


@pytest.mark.asyncio
async def test_tool_call_round_trip_on_an_openai_model() -> None:
    backend = LiteLLMBackend(provider="openai")
    body: dict[str, Any] = {
        "model": "gpt-6.1-sol",
        "max_tokens": 4096,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "xhigh"},
        "tools": [*SERVER_TOOLS, _tool("get_weather")],
        "messages": [USER_TURN],
    }
    upstream = AsyncMock(
        side_effect=[
            _completion(tool_call=("call_1", "get_weather", '{"city": "Paris"}')),
            _completion(content="18C, light rain."),
        ]
    )

    with patch("headroom.backends.litellm.acompletion", upstream):
        first = await backend.send_message(body, {"x-api-key": "sk-ant-not-for-openai"})
        tool_use = first.body["content"][0]
        body["messages"] = [
            USER_TURN,
            {"role": "assistant", "content": first.body["content"]},
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": tool_use["id"], "content": "18C rain"}
                ],
            },
        ]
        second = await backend.send_message(body, {"x-api-key": "sk-ant-not-for-openai"})

    assert first.body["stop_reason"] == "tool_use"
    assert tool_use == {
        "type": "tool_use",
        "id": "call_1",
        "name": "get_weather",
        "input": {"city": "Paris"},
    }
    assert second.body["content"] == [{"type": "text", "text": "18C, light rain."}]
    assert second.body["stop_reason"] == "end_turn"

    first_call, second_call = (call.kwargs for call in upstream.call_args_list)
    assert first_call["model"] == "openai/gpt-6.1-sol"
    assert first_call["reasoning_effort"] == "high"  # xhigh clamps to what OpenAI takes
    assert [t["function"]["name"] for t in first_call["tools"]] == ["get_weather"]
    assert "api_key" not in first_call  # an sk-ant- key cannot authenticate OpenAI
    assert second_call["messages"][1:] == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "18C rain"},
    ]


@pytest.mark.parametrize(
    ("request_fields", "expected"),
    [
        ({}, None),
        ({"thinking": {"type": "disabled"}}, None),
        ({"thinking": {"type": "adaptive"}}, None),
        ({"thinking": {"type": "enabled", "budget_tokens": 1024}}, "low"),
        ({"thinking": {"type": "enabled", "budget_tokens": 2048}}, "medium"),
        ({"thinking": {"type": "enabled", "budget_tokens": 31999}}, "high"),
        ({"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}}, "low"),
        # A malformed effort falls back to the thinking config instead of failing.
        ({"output_config": {"effort": []}}, None),
        ({"output_config": {"effort": {"x": 1}}}, None),
        (
            {
                "thinking": {"type": "enabled", "budget_tokens": 2048},
                "output_config": {"effort": []},
            },
            "medium",
        ),
    ],
)
@pytest.mark.asyncio
async def test_reasoning_effort_follows_the_claude_thinking_config(
    request_fields: dict[str, Any], expected: str | None
) -> None:
    backend = LiteLLMBackend(provider="openai")
    body = {"model": "gpt-6-luna", "messages": [USER_TURN], **request_fields}
    upstream = AsyncMock(return_value=_completion(content="ok"))

    with patch("headroom.backends.litellm.acompletion", upstream):
        await backend.send_message(body, {})

    assert upstream.call_args.kwargs.get("reasoning_effort") == expected
    assert "thinking" not in upstream.call_args.kwargs


@pytest.mark.asyncio
async def test_streamed_tool_call_arrives_as_anthropic_events() -> None:
    backend = LiteLLMBackend(provider="openai")

    def chunk(*, tool_call: Any = None, finish: str | None = None, usage: Any = None):
        delta = SimpleNamespace(content=None, tool_calls=[tool_call] if tool_call else None)
        return SimpleNamespace(
            choices=[SimpleNamespace(delta=delta, finish_reason=finish)], usage=usage
        )

    async def chunks():
        opening = SimpleNamespace(name="get_weather", arguments="")
        yield chunk(tool_call=SimpleNamespace(index=0, id="call_1", function=opening))
        for piece in ('{"city":', ' "Paris"}'):
            function = SimpleNamespace(name=None, arguments=piece)
            yield chunk(tool_call=SimpleNamespace(index=0, id=None, function=function))
        yield chunk(finish="tool_calls", usage=_usage())

    upstream = AsyncMock(return_value=chunks())
    body = {
        "model": "gpt-6-luna",
        "stream": True,
        "thinking": {"type": "enabled", "budget_tokens": 8000},
        "tools": [*SERVER_TOOLS, _tool("get_weather")],
        "messages": [USER_TURN],
    }

    with patch("headroom.backends.litellm.acompletion", upstream):
        events = [event.data async for event in backend.stream_message(body, {})]

    assert upstream.call_args.kwargs["reasoning_effort"] == "high"
    assert [t["function"]["name"] for t in upstream.call_args.kwargs["tools"]] == ["get_weather"]
    assert [event["type"] for event in events] == [
        "message_start",
        "upstream_answered",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert events[2]["content_block"] == {
        "type": "tool_use",
        "id": "call_1",
        "name": "get_weather",
        "input": {},
    }
    assert events[3]["delta"]["partial_json"] == '{"city": "Paris"}'
    assert events[5]["delta"]["stop_reason"] == "tool_use"
    assert events[5]["usage"] == {"output_tokens": 7, "input_tokens": 20}


def _tool_chunk(*, tool_call: Any = None, finish: str | None = None, usage: Any = None):
    delta = SimpleNamespace(content=None, tool_calls=[tool_call] if tool_call else None)
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish)], usage=usage
    )


def _call(arguments: str, *, opening: bool, index: int = 0) -> SimpleNamespace:
    function = SimpleNamespace(name="get_weather" if opening else None, arguments=arguments)
    call_id = f"call_{index + 1}" if opening else None
    return SimpleNamespace(index=index, id=call_id, function=function)


@pytest.mark.parametrize(
    ("opening_arguments", "pieces"),
    [
        # GPT-6 through litellm's Responses bridge: whole arguments, then a replay.
        ('{"city":"Paris"}', ['{"cit', 'y":"P', 'aris"', "}"]),
        # A replay whose last chunk runs past the arguments: one object, then the rest.
        ('{"city":"Paris"}', ['{"cit', 'y":"Paris"} ']),
        # Whole arguments and nothing after: sent once, before the block closes.
        ('{"city":"Paris"}', []),
        # Whole arguments, then a fragment that is not a replay: both, in order.
        ('{"city":"Paris"}', [" "]),
        # A replay cut short: the held arguments, not the partial replay.
        ('{"city":"Paris"}', ['{"cit']),
        # A prefix on the opening chunk is part of the stream, never held.
        ('{"ci', ['ty":"Paris"}']),
        # The usual chat-completions shape.
        ("", ['{"city":', '"Paris"}']),
    ],
)
@pytest.mark.asyncio
async def test_streamed_tool_arguments_reach_the_client_once(
    opening_arguments: str, pieces: list[str]
) -> None:
    async def chunks():
        yield _tool_chunk(tool_call=_call(opening_arguments, opening=True))
        for piece in pieces:
            yield _tool_chunk(tool_call=_call(piece, opening=False))
        yield _tool_chunk(finish="tool_calls", usage=_usage())

    backend = LiteLLMBackend(provider="openai")
    body = {
        "model": "gpt-6-luna",
        "stream": True,
        "tools": [_tool("get_weather")],
        "messages": [USER_TURN],
    }
    with patch("headroom.backends.litellm.acompletion", AsyncMock(return_value=chunks())):
        events = [e.data async for e in backend.stream_message(body, {})]

    sent = "".join(e["delta"]["partial_json"] for e in events if e["type"] == "content_block_delta")
    assert json.loads(sent) == {"city": "Paris"}
    assert sent.count("Paris") == 1
    stop = next(i for i, e in enumerate(events) if e["type"] == "content_block_stop")
    assert all(e["type"] != "content_block_delta" for e in events[stop:])


PARIS = '{"city":"Paris"}'
ROME = '{"city":"Rome"}'


@pytest.mark.parametrize(
    "calls",
    [
        # Interleaved partial openings: index 0 opens with a prefix, index 1
        # opens, and only then does the rest of index 0 arrive.
        [(0, '{"city":', True), (1, ROME, True), (0, '"Paris"}', False)],
        [
            (0, '{"city":', True),
            (1, '{"city":', True),
            (0, '"Paris"}', False),
            (1, '"Rome"}', False),
        ],
        # Two calls open with whole arguments before either replay arrives.
        [(0, PARIS, True), (1, ROME, True), (0, PARIS, False), (1, ROME, False)],
        # The late complete replay has trailing whitespace.
        [(0, PARIS, True), (1, ROME, True), (0, PARIS + " ", False), (1, ROME, False)],
    ],
)
@pytest.mark.asyncio
async def test_parallel_tool_calls_arrive_whole_and_framed(
    calls: list[tuple[int, str, bool]],
) -> None:
    async def chunks():
        for index, arguments, opening in calls:
            yield _tool_chunk(tool_call=_call(arguments, opening=opening, index=index))
        yield _tool_chunk(finish="tool_calls", usage=_usage())

    backend = LiteLLMBackend(provider="openai")
    body = {
        "model": "gpt-6-luna",
        "stream": True,
        "tools": [_tool("get_weather")],
        "messages": [USER_TURN],
    }
    with patch("headroom.backends.litellm.acompletion", AsyncMock(return_value=chunks())):
        events = [e.data async for e in backend.stream_message(body, {})]

    started: list[int] = []
    closed: set[int] = set()
    sent: dict[int, str] = {}
    for event in events:
        if event["type"] == "content_block_start":
            assert event["index"] not in started
            started.append(event["index"])
        elif event["type"] == "content_block_stop":
            assert event["index"] in started and event["index"] not in closed
            closed.add(event["index"])
        elif event["type"] == "content_block_delta":
            assert event["index"] in started and event["index"] not in closed
            sent[event["index"]] = sent.get(event["index"], "") + event["delta"]["partial_json"]
    assert started == [0, 1] and closed == {0, 1}
    assert [json.loads(sent[i]) for i in started] == [{"city": "Paris"}, {"city": "Rome"}]


@pytest.mark.asyncio
async def test_text_between_tool_argument_fragments_keeps_the_call_whole() -> None:
    # Tool index 0 opens with a prefix, a text delta arrives, then the rest of index 0.
    def text_chunk(text: str) -> SimpleNamespace:
        delta = SimpleNamespace(content=text, tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=None)])

    async def chunks():
        yield _tool_chunk(tool_call=_call('{"city":', opening=True))
        yield text_chunk("Checking ")
        yield text_chunk("the weather.")
        yield _tool_chunk(tool_call=_call('"Paris"}', opening=False))
        yield _tool_chunk(finish="tool_calls", usage=_usage())

    backend = LiteLLMBackend(provider="openai")
    body = {
        "model": "gpt-6-luna",
        "stream": True,
        "tools": [_tool("get_weather")],
        "messages": [USER_TURN],
    }
    with patch("headroom.backends.litellm.acompletion", AsyncMock(return_value=chunks())):
        events = [e.data async for e in backend.stream_message(body, {})]

    started: dict[int, str] = {}
    closed: set[int] = set()
    sent: dict[int, str] = {}
    for event in events:
        if event["type"] == "content_block_start":
            assert event["index"] not in started
            started[event["index"]] = event["content_block"]["type"]
        elif event["type"] == "content_block_stop":
            assert event["index"] in started and event["index"] not in closed
            closed.add(event["index"])
        elif event["type"] == "content_block_delta":
            assert event["index"] in started and event["index"] not in closed
            delta = event["delta"]
            piece = delta["text"] if delta["type"] == "text_delta" else delta["partial_json"]
            sent[event["index"]] = sent.get(event["index"], "") + piece
    assert started == {0: "text", 1: "tool_use"} and closed == {0, 1}
    assert sent[0] == "Checking the weather."
    assert json.loads(sent[1]) == {"city": "Paris"}


CLIENT_BUILTINS = [
    {"type": "bash_20250124", "name": "bash"},
    {"type": "text_editor_20250728", "name": "str_replace_based_edit_tool"},
]


def _sent_tools(kwargs: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {t["function"]["name"]: t["function"] for t in kwargs.get("tools", [])}


async def _send(body: dict[str, Any], *, stream: bool) -> tuple[AsyncMock, list[dict[str, Any]]]:
    """Send ``body`` both ways; return the upstream mock and the reply (body or events)."""
    backend = LiteLLMBackend(provider="openai")

    async def no_chunks():
        return
        yield  # pragma: no cover

    upstream = AsyncMock(return_value=no_chunks() if stream else _completion(content="ok"))
    with patch("headroom.backends.litellm.acompletion", upstream):
        if stream:
            return upstream, [e.data async for e in backend.stream_message(body, {})]
        response = await backend.send_message(body, {})
        return upstream, [{"status": response.status_code, **response.body}]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_client_builtins_stay_with_parameters_and_server_tools_go(stream: bool) -> None:
    body = {
        "model": "gpt-6-luna",
        "tools": [*SERVER_TOOLS, *CLIENT_BUILTINS, _tool("get_weather")],
        "messages": [USER_TURN],
    }
    upstream, _ = await _send(body, stream=stream)

    sent = _sent_tools(upstream.call_args.kwargs)
    assert list(sent) == ["bash", "str_replace_based_edit_tool", "get_weather"]
    assert sent["bash"]["parameters"]["properties"]["command"]["type"] == "string"
    assert sent["str_replace_based_edit_tool"]["parameters"]["required"] == ["command", "path"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_tool_metadata_is_not_sent_as_a_function(stream: bool) -> None:
    # An MCP toolset and a loaded-tool reference describe tools; neither is one.
    body = {
        "model": "gpt-6-luna",
        "tools": [
            _tool("lookup"),
            {"type": "mcp_toolset", "mcp_server_name": "docs"},
            {"type": "tool_reference", "name": "lookup"},
        ],
        "tool_choice": {"type": "tool", "name": "lookup"},
        "messages": [USER_TURN],
    }
    upstream, _ = await _send(body, stream=stream)

    sent = upstream.call_args.kwargs["tools"]
    assert [t["function"]["name"] for t in sent] == ["lookup"]
    assert upstream.call_args.kwargs["tool_choice"]["function"]["name"] == "lookup"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", [["custom"], {"name": "custom"}])
@pytest.mark.asyncio
async def test_a_tool_with_a_malformed_type_is_still_sent(stream: bool, kind: Any) -> None:
    # The converter ignores ``type``; a non-string one must not abort the request.
    body = {
        "model": "gpt-6-luna",
        "tools": [{**_tool("lookup"), "type": kind}],
        "messages": [USER_TURN],
    }
    upstream, _ = await _send(body, stream=stream)

    sent = upstream.call_args.kwargs["tools"]
    assert [t["function"]["name"] for t in sent] == ["lookup"]


@pytest.mark.asyncio
async def test_a_claude_target_keeps_its_tools_as_sent() -> None:
    # Only another vendor's model loses server tools or gains built-in parameters.
    backend = LiteLLMBackend(provider="bedrock")
    body = {
        "model": "claude-sonnet-4-5",
        "tools": [*SERVER_TOOLS, *CLIENT_BUILTINS],
        "tool_choice": {"type": "tool", "name": "web_search"},
        "messages": [USER_TURN],
    }
    upstream = AsyncMock(return_value=_completion(content="ok"))
    with patch("headroom.backends.litellm.acompletion", upstream):
        await backend.send_message(body, {})

    sent = _sent_tools(upstream.call_args.kwargs)
    assert list(sent) == [
        "tool_search_tool_regex",
        "web_search",
        "bash",
        "str_replace_based_edit_tool",
    ]
    assert "parameters" not in sent["bash"]
    assert upstream.call_args.kwargs["tool_choice"]["function"]["name"] == "web_search"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("tools", "tool_choice"),
    [
        ([*SERVER_TOOLS, _tool("get_weather")], {"type": "tool", "name": "web_search"}),
        (SERVER_TOOLS, {"type": "any"}),
        # A forced name that was never defined is as unanswerable as a dropped one.
        ([], {"type": "tool", "name": "lookup"}),
        (SERVER_TOOLS, {"type": "tool", "name": "lookup"}),
        ([_tool("get_weather")], {"type": "tool", "name": "lookup"}),
    ],
)
@pytest.mark.asyncio
async def test_a_choice_that_cannot_be_honoured_is_refused_before_openai(
    stream: bool, tools: list[dict[str, Any]], tool_choice: dict[str, Any]
) -> None:
    body = {
        "model": "gpt-6-luna",
        "tools": tools,
        "tool_choice": tool_choice,
        "messages": [USER_TURN],
    }
    upstream, reply = await _send(body, stream=stream)

    upstream.assert_not_called()
    (error,) = reply
    assert error["type"] == "error"
    assert error["error"]["type"] == "invalid_request_error"
    assert "Anthropic" in error["error"]["message"]
    if not stream:
        assert error["status"] == 400


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("tools", "tool_choice", "reason"),
    [
        (None, {"type": "any"}, "defines no tools"),
        (None, "required", "defines no tools"),
        ([], {"type": "any"}, "defines no tools"),
        # The legacy string form demands a tool just as {"type": "any"} does.
        ([SERVER_TOOLS[1]], "required", "only Anthropic runs"),
    ],
)
@pytest.mark.asyncio
async def test_a_required_tool_with_none_to_send_is_refused_before_openai(
    stream: bool, tools: list[dict[str, Any]] | None, tool_choice: Any, reason: str
) -> None:
    body: dict[str, Any] = {
        "model": "gpt-6-luna",
        "tool_choice": tool_choice,
        "messages": [USER_TURN],
    }
    if tools is not None:
        body["tools"] = tools
    upstream, reply = await _send(body, stream=stream)

    upstream.assert_not_called()
    (error,) = reply
    assert error["type"] == "error"
    assert error["error"]["type"] == "invalid_request_error"
    assert reason in error["error"]["message"]
    if not stream:
        assert error["status"] == 400


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("tool_choice", [{"type": "auto"}, {"type": "none"}])
@pytest.mark.asyncio
async def test_a_free_choice_is_dropped_with_the_last_tool(
    stream: bool, tool_choice: dict[str, Any]
) -> None:
    # OpenAI refuses a tool_choice with no tools; with none left, neither is sent.
    body = {
        "model": "gpt-6-luna",
        "tools": SERVER_TOOLS,
        "tool_choice": tool_choice,
        "messages": [USER_TURN],
    }
    upstream, _ = await _send(body, stream=stream)

    assert "tools" not in upstream.call_args.kwargs
    assert "tool_choice" not in upstream.call_args.kwargs


@pytest.mark.asyncio
async def test_forcing_a_kept_tool_still_forces_it() -> None:
    body = {
        "model": "gpt-6-luna",
        "tools": [*SERVER_TOOLS, _tool("get_weather")],
        "tool_choice": {"type": "tool", "name": "get_weather"},
        "messages": [USER_TURN],
    }
    upstream, _ = await _send(body, stream=False)

    assert upstream.call_args.kwargs["tool_choice"] == {
        "type": "function",
        "function": {"name": "get_weather"},
    }


def test_headroom_does_not_inject_tool_search_into_a_cross_vendor_request(monkeypatch) -> None:  # noqa: ANN001
    received: list[dict[str, Any]] = []

    class _Backend:
        name = "stub-openai"

        async def send_message(self, body: dict[str, Any], headers: dict[str, str]):
            received.append(body)
            return BackendResponse(
                body={
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "ok"}],
                    "model": body["model"],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
                status_code=200,
                headers={"content-type": "application/json"},
            )

    monkeypatch.setenv("HEADROOM_TOOL_SEARCH", "1")
    monkeypatch.setattr(BackendResolver, "_build", lambda self, provider: _Backend())
    app = create_app(ProxyConfig(optimize=False, cache_enabled=False, rate_limit_enabled=False))

    @app.middleware("http")
    async def publish_advice(request, call_next):  # noqa: ANN001, ANN202
        request.state.headroom_route = RouteAdvice(model="gpt-6-luna", provider="openai")
        return await call_next(request)

    # Enough tools that the injector would defer them on the direct Anthropic path.
    tools = [_tool(f"mcp__srv__tool_{i}") for i in range(40)]
    with TestClient(app) as client:
        response = client.post(
            "/v1/messages",
            json={
                "model": "claude-sonnet-5",
                "max_tokens": 64,
                "tools": tools,
                "messages": [USER_TURN],
            },
            headers={"x-api-key": "sk-ant-test", "anthropic-version": "2023-06-01"},
        )

    assert response.status_code == 200, response.text
    assert received[0]["model"] == "gpt-6-luna"
    assert received[0]["tools"] == tools


@pytest.fixture
def openai_server() -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """A local stand-in for OpenAI that records each request body and refuses it."""
    received: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            received.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            reply = json.dumps({"error": {"message": "recorded", "type": "invalid_request_error"}})
            self.send_response(400)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply.encode())

        def log_message(self, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1", received
    server.shutdown()
    thread.join()


async def _upstream_payload(
    body: dict[str, Any], *, stream: bool, server: tuple[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    """The JSON litellm sends OpenAI for ``body``, after its own translation."""
    api_base, received = server
    real = litellm_backend.acompletion

    async def to_local_server(**kwargs: Any) -> Any:
        return await real(**kwargs, api_base=api_base, api_key="sk-test")

    backend = LiteLLMBackend(provider="openai")
    with patch("headroom.backends.litellm.acompletion", to_local_server):
        if stream:
            async for _ in backend.stream_message({**body, "stream": True}, {}):
                pass
        else:
            await backend.send_message(body, {})
    (payload,) = received
    return payload


def _sent_effort(payload: dict[str, Any]) -> str | None:
    """``reasoning_effort`` on Chat Completions, ``reasoning.effort`` on Responses."""
    return payload.get("reasoning_effort") or (payload.get("reasoning") or {}).get("effort")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("model", "request_fields", "expected"),
    [
        ("gpt-5-pro", {"thinking": {"type": "enabled", "budget_tokens": 1024}}, "high"),
        ("gpt-5-pro-2025-10-06", {"output_config": {"effort": "medium"}}, "high"),
        ("gpt-5.2-pro", {"thinking": {"type": "enabled", "budget_tokens": 1024}}, "medium"),
        ("gpt-5.2-pro-2025-12-11", {"output_config": {"effort": "low"}}, "medium"),
        ("gpt-5.4-pro", {"thinking": {"type": "enabled", "budget_tokens": 1024}}, "medium"),
        ("gpt-5.4-pro-2026-03-05", {"output_config": {"effort": "max"}}, "high"),
        ("gpt-5.2", {"thinking": {"type": "enabled", "budget_tokens": 1024}}, "low"),
    ],
)
@pytest.mark.asyncio
async def test_effort_is_one_the_target_model_takes(
    openai_server: tuple[str, list[dict[str, Any]]],
    stream: bool,
    model: str,
    request_fields: dict[str, Any],
    expected: str,
) -> None:
    body = {"model": model, "messages": [USER_TURN], **request_fields}

    payload = await _upstream_payload(body, stream=stream, server=openai_server)

    assert _sent_effort(payload) == expected


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("model", ["gpt-6-luna", "gpt-6-uncatalogued", "gpt-4o"])
@pytest.mark.asyncio
async def test_a_forced_tool_choice_reaches_openai_with_an_effort(
    openai_server: tuple[str, list[dict[str, Any]]], stream: bool, model: str
) -> None:
    # gpt-6-uncatalogued stands for any GPT-6 model litellm's catalog lacks
    # (gpt-6-luna in the locked litellm): litellm lists no tool_choice for it.
    body = {
        "model": model,
        "output_config": {"effort": "high"},
        "tools": [_tool("get_weather")],
        "tool_choice": {"type": "tool", "name": "get_weather"},
        "messages": [USER_TURN],
    }

    payload = await _upstream_payload(body, stream=stream, server=openai_server)

    assert payload["tool_choice"] in (
        {"type": "function", "function": {"name": "get_weather"}},  # Chat Completions
        {"type": "function", "name": "get_weather"},  # Responses
    )
    assert _sent_effort(payload) == (None if model == "gpt-4o" else "high")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("model", "expected"),
    [
        # Reasoning models: no stop, and with an effort no top_p or temperature but 1.
        ("gpt-5.2", {"effort": "high"}),
        ("gpt-5.2-pro", {"effort": "high"}),
        ("gpt-6-luna", {"effort": "high"}),
        # A model that takes no effort keeps them all.
        ("gpt-4o", {"effort": None, "stop": ["END"], "temperature": 0.7, "top_p": 0.9}),
    ],
)
@pytest.mark.asyncio
async def test_settings_the_target_refuses_are_left_out(
    openai_server: tuple[str, list[dict[str, Any]]],
    stream: bool,
    model: str,
    expected: dict[str, Any],
) -> None:
    body = {
        "model": model,
        "output_config": {"effort": "high"},
        "stop_sequences": ["END"],
        "temperature": 0.7,
        "top_p": 0.9,
        "tools": [_tool("get_weather")],
        "tool_choice": {"type": "tool", "name": "get_weather"},
        "messages": [USER_TURN],
    }

    payload = await _upstream_payload(body, stream=stream, server=openai_server)

    sent = {k: payload[k] for k in ("stop", "temperature", "top_p") if k in payload}
    assert {"effort": _sent_effort(payload), **sent} == expected
    assert payload["tool_choice"] in (
        {"type": "function", "function": {"name": "get_weather"}},
        {"type": "function", "name": "get_weather"},
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_temperature_one_stays_with_an_effort(
    openai_server: tuple[str, list[dict[str, Any]]], stream: bool
) -> None:
    body = {
        "model": "gpt-5.2",
        "output_config": {"effort": "high"},
        "temperature": 1,
        "messages": [USER_TURN],
    }

    payload = await _upstream_payload(body, stream=stream, server=openai_server)

    assert payload["temperature"] == 1
    assert _sent_effort(payload) == "high"
