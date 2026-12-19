"""Tests for ``TurnContext.tool_choice`` and forced-tool protection (#5317).

Request turn hooks (such as ``headroom-tool-search``) need to see the effective
``tool_choice`` so they never defer or drop a tool that the caller forced. Even
when a hook ignores ``ctx.tool_choice``, ``run_request_hooks`` keeps forced
tools that were declared pre-hook present in ``ctx.tools`` so the outgoing
``tool_choice`` and ``tools`` remain consistent.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import pytest

from headroom.proxy.gateway_turn import GatewayCapabilities, RequestTransformer
from headroom.proxy.turn_hooks import (
    TurnContext,
    clear_turn_hooks,
    forced_tool_names,
    register_turn_hook,
    run_request_hooks,
)


@pytest.fixture(autouse=True)
def _clean_hooks():
    clear_turn_hooks()
    yield
    clear_turn_hooks()


def _openai_chat_tool(name: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"Tool {name} " + ("x " * 30),
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        },
    }


def _openai_responses_tool(name: str) -> dict[str, Any]:
    return {
        "type": "function",
        "name": name,
        "description": f"Tool {name} " + ("x " * 30),
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
    }


def _anthropic_tool(name: str) -> dict[str, Any]:
    return {
        "name": name,
        "description": f"Tool {name} " + ("x " * 30),
        "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
    }


# --- forced_tool_names parsing -----------------------------------------------


@pytest.mark.parametrize(
    ("tool_choice", "expected"),
    [
        (None, frozenset()),
        ("auto", frozenset()),
        ("none", frozenset()),
        ("required", frozenset()),
        ({"type": "auto"}, frozenset()),
        ({"type": "any"}, frozenset()),
        ({"type": "function", "function": {"name": "get_weather"}}, frozenset({"get_weather"})),
        ({"type": "function", "name": "run_sql"}, frozenset({"run_sql"})),
        ({"type": "tool", "name": "Read"}, frozenset({"Read"})),
        (
            {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "required",
                    "tools": [
                        {"type": "function", "function": {"name": "alpha"}},
                        {"type": "function", "function": {"name": "beta"}},
                    ],
                },
            },
            frozenset({"alpha", "beta"}),
        ),
        (
            {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [{"type": "function", "name": "gamma"}],
            },
            frozenset({"gamma"}),
        ),
    ],
)
def test_forced_tool_names(tool_choice: Any, expected: frozenset[str]) -> None:
    assert forced_tool_names(tool_choice) == expected


# --- run_request_hooks unit behavior -----------------------------------------


def test_unaware_hook_cannot_drop_forced_tool_and_savings_stay_honest() -> None:
    """An unaware hook that drops a forced tool has that tool restored before accounting."""

    class _BlindDeferHook:
        name = "blind_defer"

        def on_request(self, ctx: TurnContext) -> None:
            ctx.tools = [ctx.tools[0]]

    register_turn_hook(_BlindDeferHook())
    tools = [_openai_chat_tool("keep_0"), _openai_chat_tool("forced_fn"), _openai_chat_tool("drop")]
    tags: dict[str, Any] = {}
    ctx = TurnContext(
        provider="openai",
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        tools=tools,
        tags=tags,
        count_tools=lambda t: len(t or []) * 100,
        tool_choice={"type": "function", "function": {"name": "forced_fn"}},
    )

    run_request_hooks(ctx)

    names = [t["function"]["name"] for t in ctx.tools]
    assert names == ["keep_0", "forced_fn"]
    # 3 tools -> 2 tools (100 tokens saved, NOT 200).
    from headroom.proxy.savings_attribution import from_tags

    assert from_tags(tags)[0]["tokens"] == 100


def test_unaware_hook_cannot_mark_forced_tool_defer_loading() -> None:
    """A hook marking a forced tool defer_loading=True is reverted to resident."""

    class _DeferFlagHook:
        name = "defer_flag"

        def on_request(self, ctx: TurnContext) -> None:
            ctx.tools = [{**t, "defer_loading": True} for t in ctx.tools]

    register_turn_hook(_DeferFlagHook())
    ctx = TurnContext(
        provider="anthropic",
        model="claude-sonnet-4-6",
        messages=[{"role": "user", "content": "hi"}],
        tools=[_anthropic_tool("alpha"), _anthropic_tool("beta")],
        tool_choice={"type": "tool", "name": "beta"},
    )

    run_request_hooks(ctx)

    by_name = {t["name"]: t for t in ctx.tools}
    assert by_name["alpha"].get("defer_loading") is True
    assert not by_name["beta"].get("defer_loading")


def test_forced_tool_not_in_original_tools_is_not_invented() -> None:
    """Malformed requests referencing an undeclared tool pass through without inventing tools."""

    class _DropHook:
        name = "drop"

        def on_request(self, ctx: TurnContext) -> None:
            ctx.tools = [ctx.tools[0]]

    register_turn_hook(_DropHook())
    ctx = TurnContext(
        provider="openai",
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        tools=[_openai_chat_tool("a"), _openai_chat_tool("b")],
        tool_choice={"type": "function", "function": {"name": "missing_fn"}},
    )

    run_request_hooks(ctx)

    assert [t["function"]["name"] for t in ctx.tools] == ["a"]


def test_auto_tool_choice_does_not_block_normal_deferral() -> None:
    """Non-specific tool_choice ('auto') lets hooks shrink tools normally."""

    class _DeferHook:
        name = "defer"

        def on_request(self, ctx: TurnContext) -> None:
            ctx.tools = [ctx.tools[0]]

    register_turn_hook(_DeferHook())
    ctx = TurnContext(
        provider="openai",
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        tools=[_openai_chat_tool("a"), _openai_chat_tool("b")],
        tool_choice="auto",
    )

    run_request_hooks(ctx)

    assert [t["function"]["name"] for t in ctx.tools] == ["a"]


def test_gateway_request_transformer_passes_tool_choice_and_keeps_forced_tool() -> None:
    """GatewayTurn's RequestTransformer forwards tool_choice to TurnContext."""
    seen: list[Any] = []

    class _InspectAndDropHook:
        name = "inspect_and_drop"
        stream_safe = True

        def on_request(self, ctx: TurnContext) -> None:
            seen.append(ctx.tool_choice)
            ctx.tools = [ctx.tools[0]]

    register_turn_hook(_InspectAndDropHook())
    tool_choice = {"type": "function", "function": {"name": "tool_2"}}
    transformer = RequestTransformer(
        provider="openai",
        model_name="gpt-4o",
        tools=[
            _openai_chat_tool("tool_0"),
            _openai_chat_tool("tool_1"),
            _openai_chat_tool("tool_2"),
        ],
        config=None,
        tags={},
        caps=GatewayCapabilities(can_redrive=True),
        tool_choice=tool_choice,
    )
    transformer.run([{"role": "user", "content": "hi"}])

    assert seen == [tool_choice]
    assert transformer.result is not None
    assert [t["function"]["name"] for t in transformer.result.tools] == ["tool_0", "tool_2"]


# --- Handler end-to-end tests: outgoing tool_choice + tools together ---------


def test_openai_chat_handler_passes_tool_choice_and_keeps_forced_tool_declared() -> None:
    """End-to-end /v1/chat/completions checks outgoing tool_choice and tools together."""
    pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from headroom.proxy.server import ProxyConfig, create_app

    seen_tool_choices: list[Any] = []

    class _UnawareDeferringHook:
        """Simulates a plugin that defers non-core tools without checking ctx.tool_choice."""

        name = "unaware_tool_search"

        def on_request(self, ctx: TurnContext) -> None:
            seen_tool_choices.append(ctx.tool_choice)
            if isinstance(ctx.tools, list) and len(ctx.tools) > 2:
                ctx.tools = [
                    ctx.tools[0],
                    {"type": "function", "function": {"name": "search_tools"}},
                ]

    register_turn_hook(_UnawareDeferringHook())
    outbound_bodies: list[dict[str, Any]] = []

    async def _fake_retry(method, url, headers, body, *args, **kwargs):  # noqa: ANN001
        outbound_bodies.append(copy.deepcopy(body))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-tc",
                "object": "chat.completion",
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55},
            },
            headers={"content-type": "application/json"},
        )

    forced_choice = {"type": "function", "function": {"name": "tool_5"}}
    config = ProxyConfig(optimize=False, cache_enabled=False, rate_limit_enabled=False)
    with TestClient(create_app(config)) as client:
        client.app.state.proxy._retry_request = _fake_retry
        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer test-key"},
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "run tool_5"}],
                "tools": [_openai_chat_tool(f"tool_{i}") for i in range(6)],
                "tool_choice": forced_choice,
                "stream": False,
            },
        )

    assert resp.status_code == 200, resp.text
    assert seen_tool_choices == [forced_choice]
    outbound = outbound_bodies[0]
    assert outbound["tool_choice"] == forced_choice
    declared_names = [t["function"]["name"] for t in outbound["tools"]]
    assert "tool_5" in declared_names
    assert "tool_0" in declared_names
    assert "search_tools" in declared_names


def test_openai_responses_handler_passes_tool_choice_and_keeps_forced_tool_declared() -> None:
    """End-to-end /v1/responses checks outgoing tool_choice and tools together."""
    pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from headroom.proxy.server import ProxyConfig, create_app

    seen_tool_choices: list[Any] = []

    class _ResponsesDeferHook:
        name = "responses_tool_search"

        def on_request(self, ctx: TurnContext) -> None:
            seen_tool_choices.append(ctx.tool_choice)
            if isinstance(ctx.tools, list) and len(ctx.tools) > 2:
                ctx.tools = [ctx.tools[0], {"type": "function", "name": "search_tools"}]

    register_turn_hook(_ResponsesDeferHook())
    outbound_bodies: list[dict[str, Any]] = []

    async def _fake_retry(method, url, headers, body, *args, **kwargs):  # noqa: ANN001
        outbound_bodies.append(copy.deepcopy(body))
        return httpx.Response(
            200,
            json={
                "id": "resp-tc",
                "object": "response",
                "model": "gpt-4o",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "ok"}],
                    }
                ],
                "usage": {"input_tokens": 50, "output_tokens": 5, "total_tokens": 55},
            },
            headers={"content-type": "application/json"},
        )

    forced_choice = {"type": "function", "name": "tool_4"}
    config = ProxyConfig(optimize=True, cache_enabled=False, rate_limit_enabled=False)
    with TestClient(create_app(config)) as client:
        client.app.state.proxy._retry_request = _fake_retry
        resp = client.post(
            "/v1/responses",
            headers={"Authorization": "Bearer test-key"},
            json={
                "model": "gpt-4o",
                "input": [{"role": "user", "content": "run tool_4"}],
                "tools": [_openai_responses_tool(f"tool_{i}") for i in range(6)],
                "tool_choice": forced_choice,
                "stream": False,
            },
        )

    assert resp.status_code == 200, resp.text
    assert seen_tool_choices == [forced_choice]
    outbound = outbound_bodies[0]
    assert outbound["tool_choice"] == forced_choice
    declared_names = [t.get("name") for t in outbound["tools"]]
    assert "tool_4" in declared_names


def test_anthropic_messages_handler_passes_tool_choice_and_keeps_forced_tool_declared() -> None:
    """End-to-end /v1/messages checks outgoing tool_choice and tools together."""
    pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from headroom.proxy.server import ProxyConfig, create_app

    seen_tool_choices: list[Any] = []

    class _AnthropicDeferHook:
        name = "anthropic_tool_search"

        def on_request(self, ctx: TurnContext) -> None:
            seen_tool_choices.append(ctx.tool_choice)
            if isinstance(ctx.tools, list) and len(ctx.tools) > 1:
                ctx.tools = [ctx.tools[0]]

    register_turn_hook(_AnthropicDeferHook())
    outbound_bodies: list[dict[str, Any]] = []

    async def _fake_retry(method, url, headers, body, *args, **kwargs):  # noqa: ANN001
        outbound_bodies.append(copy.deepcopy(body))
        return httpx.Response(
            200,
            json={
                "id": "msg_tc",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 20, "output_tokens": 3},
            },
        )

    forced_choice = {"type": "tool", "name": "SpecialTool"}
    config = ProxyConfig(
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        ccr_inject_tool=False,
        ccr_handle_responses=False,
        ccr_context_tracking=False,
        image_optimize=False,
    )
    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy
        proxy.pipeline_extensions.emit = lambda *args, **kwargs: SimpleNamespace(
            messages=kwargs.get("messages"),
            tools=kwargs.get("tools"),
            headers=kwargs.get("headers"),
            metadata=kwargs.get("metadata"),
        )
        proxy._retry_request = _fake_retry
        resp = client.post(
            "/v1/messages",
            headers={"x-api-key": "test-key", "anthropic-version": "2023-06-01"},
            json={
                "model": "claude-sonnet-4-6",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "use SpecialTool"}],
                "tools": [_anthropic_tool("Read"), _anthropic_tool("SpecialTool")],
                "tool_choice": forced_choice,
            },
        )

    assert resp.status_code == 200, resp.text
    assert seen_tool_choices == [forced_choice]
    outbound = outbound_bodies[0]
    assert outbound["tool_choice"] == forced_choice
    declared_names = [t.get("name") for t in outbound["tools"]]
    assert "SpecialTool" in declared_names
