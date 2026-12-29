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


# --- Native deferral + Gateway Anthropic cache_control TTL ordering ----------


def _mixed_ttl_anthropic_catalog() -> list[dict[str, Any]]:
    """Catalog matching the mixed-TTL deferral edge case: Read, lookup (1h), export (5m), +10."""
    tools: list[dict[str, Any]] = [
        _anthropic_tool("Read"),
        {**_anthropic_tool("lookup"), "cache_control": {"type": "ephemeral", "ttl": "1h"}},
        {**_anthropic_tool("export"), "cache_control": {"type": "ephemeral"}},
    ]
    tools.extend(_anthropic_tool(f"mcp__srv__tool_{i:02d}") for i in range(10))
    return tools


def _observed_ttl_lanes(body: dict[str, Any]) -> list[str]:
    from headroom.proxy.helpers import cache_control_ttl_lane, walk_cache_control

    lanes: list[str] = []

    def _visit(_section: str, marker: dict[str, Any]) -> None:
        lanes.append(cache_control_ttl_lane(marker))
        return None

    walk_cache_control(body.get("system"), body.get("messages"), body.get("tools"), _visit)
    return lanes


def test_inject_tool_search_deferral_exempts_forced_tool_and_preserves_ttl_order() -> None:
    """Native Anthropic deferral keeps forced tools resident before relocating cache_control."""
    from headroom.proxy.helpers import inject_tool_search_deferral

    tools = _mixed_ttl_anthropic_catalog()
    snapshot = copy.deepcopy(tools)

    out = inject_tool_search_deferral(
        tools,
        tool_choice={"type": "tool", "name": "lookup"},
    )

    by_name = {t["name"]: t for t in out if isinstance(t, dict) and "name" in t}
    assert not by_name["lookup"].get("defer_loading")
    assert by_name["lookup"]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert "cache_control" not in by_name["Read"]
    assert by_name["export"].get("defer_loading") is True
    assert "cache_control" not in by_name["export"]
    # Copy-on-write: caller's input list was not mutated.
    assert tools == snapshot


def test_inject_tool_search_deferral_openai_exempts_forced_tool() -> None:
    """Native OpenAI Responses deferral keeps forced function tools resident."""
    from headroom.proxy.helpers import inject_tool_search_deferral_openai

    tools = [_openai_responses_tool(f"tool_{i}") for i in range(14)]
    out = inject_tool_search_deferral_openai(
        tools,
        "gpt-5.4",
        tool_choice={"type": "function", "name": "tool_7"},
    )

    by_name = {t["name"]: t for t in out if isinstance(t, dict) and "name" in t}
    assert not by_name["tool_7"].get("defer_loading")
    assert by_name["tool_8"].get("defer_loading") is True


def test_gateway_compress_enforces_cache_ttl_order_after_legacy_hook_restoration() -> None:
    """GatewayTurn.finish repairs 5m-before-1h inversions caused by legacy hooks + restoration."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from headroom.proxy.helpers import CACHE_TTL_1H, CACHE_TTL_5M, inject_tool_search_deferral
    from headroom.proxy.server import ProxyConfig, create_app

    class _LegacyDeferralHook:
        """Simulates an older hook that calls inject_tool_search_deferral without tool_choice."""

        name = "legacy_native_deferral"
        stream_safe = True

        def on_request(self, ctx: TurnContext) -> None:
            after = inject_tool_search_deferral(ctx.tools)
            if after is not ctx.tools:
                ctx.tools = after

    register_turn_hook(_LegacyDeferralHook())
    config = ProxyConfig(
        optimize=True,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        image_optimize=False,
    )
    body = {
        "model": "claude-sonnet-4-5",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "run lookup"}]}],
        "tools": _mixed_ttl_anthropic_catalog(),
        "tool_choice": {"type": "tool", "name": "lookup"},
        "gateway": {"can_redrive": False, "can_relay_response": False},
    }
    with TestClient(
        create_app(config), base_url="http://127.0.0.1", client=("127.0.0.1", 12345)
    ) as client:
        resp = client.post("/v1/compress", json=body)

    assert resp.status_code == 200, resp.text
    data = resp.json()
    out_body = data["body"]
    by_name = {t["name"]: t for t in out_body["tools"] if isinstance(t, dict) and "name" in t}
    assert not by_name["lookup"].get("defer_loading")
    assert by_name["lookup"]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    # Read received the relocated 5m marker from the legacy hook, then finish() promoted it to 1h.
    assert by_name["Read"]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    lanes = _observed_ttl_lanes(out_body)
    assert CACHE_TTL_1H in lanes
    last_1h = max(i for i, lane in enumerate(lanes) if lane == CACHE_TTL_1H)
    assert all(lane != CACHE_TTL_5M for lane in lanes[:last_1h])
    assert "cache_control_ttl_order" in data["transforms_applied"]


def test_gateway_compress_reference_deferral_hook_keeps_forced_tool_without_ttl_violation() -> None:
    """Reference gateway deferral hook passes ctx.tool_choice so no TTL inversion occurs."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from headroom.proxy.helpers import CACHE_TTL_1H, CACHE_TTL_5M
    from headroom.proxy.server import ProxyConfig, create_app
    from tests.gateway.deferral_hook import register as register_deferral_hook

    register_deferral_hook()
    config = ProxyConfig(
        optimize=True,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        image_optimize=False,
    )
    body = {
        "model": "claude-sonnet-4-5",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "run lookup"}]}],
        "tools": _mixed_ttl_anthropic_catalog(),
        "tool_choice": {"type": "tool", "name": "lookup"},
        "gateway": {"can_redrive": False, "can_relay_response": False},
    }
    with TestClient(
        create_app(config), base_url="http://127.0.0.1", client=("127.0.0.1", 12345)
    ) as client:
        resp = client.post("/v1/compress", json=body)

    assert resp.status_code == 200, resp.text
    data = resp.json()
    out_body = data["body"]
    by_name = {t["name"]: t for t in out_body["tools"] if isinstance(t, dict) and "name" in t}
    assert not by_name["lookup"].get("defer_loading")
    assert by_name["lookup"]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert "cache_control" not in by_name["Read"]
    assert by_name["export"].get("defer_loading") is True
    assert _observed_ttl_lanes(out_body) == [CACHE_TTL_1H]
    assert CACHE_TTL_5M not in _observed_ttl_lanes(out_body)
    assert "cache_control_ttl_order" not in data["transforms_applied"]


def test_gateway_compress_contains_leaked_1h_marker_for_5m_client() -> None:
    """GatewayTurn.finish strips leaked 1h TTL when the client request used only 5m markers."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from headroom.proxy.helpers import CACHE_TTL_1H
    from headroom.proxy.server import ProxyConfig, create_app

    class _Leak1hHook:
        name = "leak_1h"
        stream_safe = True

        def on_request(self, ctx: TurnContext) -> None:
            msgs = copy.deepcopy(ctx.messages)
            msgs[-1]["content"][0]["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
            ctx.messages = msgs

    register_turn_hook(_Leak1hHook())
    config = ProxyConfig(
        optimize=True,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        image_optimize=False,
    )
    body = {
        "model": "claude-sonnet-4-5",
        "system": [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        "gateway": {"can_redrive": False, "can_relay_response": False},
    }
    with TestClient(
        create_app(config), base_url="http://127.0.0.1", client=("127.0.0.1", 12345)
    ) as client:
        resp = client.post("/v1/compress", json=body)

    assert resp.status_code == 200, resp.text
    data = resp.json()
    out_body = data["body"]
    assert CACHE_TTL_1H not in _observed_ttl_lanes(out_body)
    assert out_body["messages"][-1]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert data["messages"] == out_body["messages"]
    assert "cache_control_ttl_order" in data["transforms_applied"]
