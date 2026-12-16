"""What the proxy itself adds to a request is a cost against its savings.

Measured on Copilot's Claude API: the ``headroom_retrieve`` tool the proxy
declares and the output shaper's steering block are billed on every turn they
are sent, yet neither was ever subtracted from the booked total. And a deferred
tool no ``tool_reference`` has loaded is not billed, so a hook condensing one
saves nothing on the bill.
"""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from headroom.proxy.helpers import _reset_session_ccr_tracker_for_test
from headroom.proxy.turn_hooks import TurnContext, clear_turn_hooks, register_turn_hook

pytest.importorskip("fastapi")


@pytest.fixture(autouse=True)
def _clean_registry(monkeypatch):
    # Built-in deferral off: these turns isolate the hook and the additions.
    monkeypatch.setenv("HEADROOM_TOOL_SEARCH", "0")
    clear_turn_hooks()
    _reset_session_ccr_tracker_for_test()  # CCR is sticky per process-wide session
    yield
    clear_turn_hooks()
    _reset_session_ccr_tracker_for_test()


def _tool(name: str, size: int = 2_000) -> dict:
    return {
        "name": name,
        "description": ("Look things up in the index. " * (size // 30)).strip(),
        "input_schema": {"type": "object"},
    }


class _DropResident:
    """Removes the tool named ``victim``: a real, billed saving."""

    name = savings_source = "tool_router"
    stream_safe = True

    def on_request(self, ctx: TurnContext) -> None:
        ctx.tools = [t for t in ctx.tools if t.get("name") != "victim"]


class _CondenseDeferred:
    """Shortens every deferred tool, in place."""

    name = savings_source = "tool_desc_trim"
    stream_safe = True

    def on_request(self, ctx: TurnContext) -> None:
        for tool in ctx.tools:
            if tool.get("defer_loading"):
                tool["description"] = "short"


def _send(
    monkeypatch,
    body: dict,
    *,
    optimize: bool = False,
    backend=None,
    upstream: str = "https://api.anthropic.com",
) -> tuple[dict, dict]:
    """POST ``body`` through the proxy; return the outcome tags and the upstream body."""
    outcome, upstream_body = _send_outcome(
        monkeypatch, body, optimize=optimize, backend=backend, upstream=upstream
    )
    return outcome.tags, upstream_body


def _send_outcome(  # noqa: ANN202
    monkeypatch,
    body: dict,
    *,
    optimize: bool = False,
    backend=None,
    upstream: str = "https://api.anthropic.com",
    booked: list | None = None,
):
    """POST ``body`` through the proxy; return the outcome and the upstream body.

    With ``booked``, the real outcome recorder runs and each saving it hands the
    cost tracker is appended to it."""
    from fastapi.testclient import TestClient

    from headroom.proxy.loopback_guard import require_loopback
    from headroom.proxy.server import ProxyConfig, create_app

    app = create_app(
        ProxyConfig(
            optimize=optimize,
            cache_enabled=False,
            rate_limit_enabled=False,
            cost_tracking_enabled=booked is not None,
            log_requests=False,
        )
    )
    app.dependency_overrides[require_loopback] = lambda: None
    outcomes: list = []
    proxy = app.state.proxy
    record = type(proxy)._record_request_outcome

    async def _spy(_self, outcome, *a, **kw):  # noqa: ANN001, ANN002, ANN003, ANN202
        outcomes.append(outcome)
        if booked is not None:
            await record(_self, outcome, *a, **kw)

    monkeypatch.setattr(type(proxy), "_record_request_outcome", _spy, raising=True)
    if booked is not None:
        record_tokens = proxy.cost_tracker.record_tokens

        def _book(model, tokens_saved, *a, **kw):  # noqa: ANN001, ANN002, ANN003, ANN202
            booked.append(tokens_saved)
            return record_tokens(model, tokens_saved, *a, **kw)

        monkeypatch.setattr(proxy.cost_tracker, "record_tokens", _book)
    if backend is not None:
        proxy.anthropic_backend = backend
    proxy.ANTHROPIC_API_URL = upstream
    with respx.mock:
        route = respx.post(f"{upstream}/v1/messages").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "a",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-5",
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 100, "output_tokens": 1},
                },
            )
        )
        with TestClient(app) as client:
            result = client.post(
                "/v1/messages",
                json={"model": "claude-sonnet-4-5", "max_tokens": 16, **body},
                headers={"x-api-key": "sk-ant-test", "anthropic-version": "2023-06-01"},
            )
    assert result.status_code == 200, result.text
    return outcomes[-1], json.loads(route.calls.last.request.content) if route.called else {}


def _count_tools(tools: list) -> int:
    from headroom.tokenizers import get_tokenizer

    return get_tokenizer("claude-sonnet-4-5").count_text(json.dumps(tools, default=str))


def _resident_saving() -> int:
    return _count_tools([_tool("keep"), _tool("victim")]) - _count_tools([_tool("keep")])


def test_a_hook_removing_a_resident_tool_books_its_tokens(monkeypatch) -> None:
    register_turn_hook(_DropResident())
    tags, _ = _send(
        monkeypatch,
        {
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [_tool("keep"), _tool("victim")],
        },
    )
    assert tags["turn_hook_tools_saved_tokens"] == _resident_saving()


def test_condensing_an_unloaded_deferred_tool_books_nothing_on_the_headline(monkeypatch) -> None:
    register_turn_hook(_CondenseDeferred())
    tags, upstream = _send(
        monkeypatch,
        {
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [_tool("keep"), {**_tool("later"), "defer_loading": True}],
        },
    )
    assert upstream["tools"][1]["description"] == "short"  # the hook did run
    assert tags.get("turn_hook_tools_saved_tokens", 0) == 0


def test_condensing_a_loaded_deferred_tool_books_its_delta_on_the_headline(monkeypatch) -> None:
    register_turn_hook(_CondenseDeferred())
    reference = {"type": "tool_reference", "tool_name": "later"}
    tags, _ = _send(
        monkeypatch,
        {
            "messages": [
                {"role": "user", "content": "find it"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "t1", "name": "search", "input": {}}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": [reference]}
                    ],
                },
            ],
            "tools": [_tool("keep"), {**_tool("later"), "defer_loading": True}],
        },
    )
    expected = _count_tools([_tool("keep"), _tool("later")]) - _count_tools(
        [_tool("keep"), {**_tool("later"), "description": "short"}]
    )
    assert tags["turn_hook_tools_saved_tokens"] == expected


def test_a_translating_backend_bills_a_deferred_tool_so_condensing_it_saves(monkeypatch) -> None:
    from types import SimpleNamespace

    from headroom.backends.base import BackendResponse

    async def _send_message(body, headers):  # noqa: ANN001, ANN202
        return BackendResponse(
            body={
                "id": "a",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 100, "output_tokens": 1},
            },
            status_code=200,
        )

    register_turn_hook(_CondenseDeferred())
    tags, _ = _send(
        monkeypatch,
        {
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [_tool("keep"), {**_tool("later"), "defer_loading": True}],
        },
        backend=SimpleNamespace(name="litellm", send_message=_send_message),
    )
    assert tags["turn_hook_tools_saved_tokens"] > 0


def test_the_retrieve_tool_the_proxy_declares_is_netted_out(monkeypatch) -> None:
    from headroom.ccr import CCR_TOOL_NAME
    from headroom.proxy.savings_attribution import from_tags
    from headroom.proxy.tool_schema_savings_policy import headline_tokens_saved

    register_turn_hook(_DropResident())
    # A headroom_retrieve call in the history makes the proxy declare the tool.
    outcome, upstream = _send_outcome(
        monkeypatch,
        {
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "r1",
                            "name": CCR_TOOL_NAME,
                            "input": {"hash": "x"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "r1", "content": "data"}],
                },
            ],
            "tools": [_tool("keep"), _tool("victim")],
        },
        optimize=True,
    )
    tags = outcome.tags
    (retrieve,) = [t for t in upstream["tools"] if t.get("name") == CCR_TOOL_NAME]
    assert tags["turn_hook_tools_saved_tokens"] == _resident_saving() - _count_tools([retrieve])
    # The retrieve tool is sent after the hook booked its row: it comes off the row too.
    headline = headline_tokens_saved(outcome.tokens_saved, tags)
    assert sum(r["tokens"] for r in from_tags(tags) if r["realized"]) == headline


def test_the_output_shaper_steering_block_is_netted_out(monkeypatch) -> None:
    from headroom.proxy.output_verbosity_policy import STEERING_SENTINEL
    from headroom.tokenizers import get_tokenizer

    monkeypatch.setenv("HEADROOM_OUTPUT_SHAPER", "1")
    monkeypatch.setenv("HEADROOM_OUTPUT_HOLDOUT", "0")
    register_turn_hook(_DropResident())
    tags, upstream = _send(
        monkeypatch,
        {
            "system": "You are terse.",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [_tool("keep"), _tool("victim")],
        },
    )
    (steering,) = [
        b["text"] for b in upstream["system"] if b.get("text", "").startswith(STEERING_SENTINEL)
    ]
    steer_tokens = get_tokenizer("claude-sonnet-4-5").count_text(steering)
    assert tags["turn_hook_tools_saved_tokens"] == _resident_saving() - steer_tokens


def test_a_deferred_unloaded_retrieve_tool_is_not_a_cost(monkeypatch) -> None:
    from headroom.ccr import CCR_TOOL_NAME

    monkeypatch.setenv("HEADROOM_TOOL_SEARCH", "1")
    monkeypatch.setenv("HEADROOM_TOOL_SEARCH_CORE_TOOLS", "keep,victim")
    register_turn_hook(_DropResident())
    tags, upstream = _send(
        monkeypatch,
        {
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "r1",
                            "name": CCR_TOOL_NAME,
                            "input": {"hash": "x"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "r1", "content": "data"}],
                },
            ],
            "tools": [_tool("keep"), _tool("victim")] + [_tool(f"t{i}") for i in range(40)],
        },
        optimize=True,
    )
    (retrieve,) = [t for t in upstream["tools"] if t.get("name") == CCR_TOOL_NAME]
    assert retrieve["defer_loading"] is True
    assert tags["turn_hook_tools_saved_tokens"] == _resident_saving()


def test_a_retrieve_tool_the_client_declared_is_not_a_proxy_cost() -> None:
    from headroom.ccr import CCR_TOOL_NAME
    from headroom.proxy.tool_schema_savings_policy import proxy_added_tools

    retrieve = _tool(CCR_TOOL_NAME)
    assert proxy_added_tools([retrieve], [retrieve], CCR_TOOL_NAME) == []
    assert proxy_added_tools([retrieve], [], CCR_TOOL_NAME) == [retrieve]


def test_a_proxy_cost_comes_off_the_tool_search_credit_once_the_rest_is_gone():
    from headroom.proxy.savings_attribution import from_tags, record_savings
    from headroom.proxy.tool_schema_savings_policy import (
        headline_tokens_saved,
        net_hook_tool_saving,
    )

    tags = {"tool_search_deferred_tokens": 400}
    record_savings(tags, "tool_search", tokens=400, estimated=True)
    saved = net_hook_tool_saving(-70, tags, 0)
    assert headline_tokens_saved(saved, tags) == 330
    assert from_tags(tags)[0]["tokens"] == 330


def test_a_reference_repair_removes_loads_nothing():
    from headroom.proxy.tool_schema_savings_policy import unbilled_deferred_tool_names

    tools = [{"name": "lookup", "defer_loading": True}]
    history = [
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_search_tool_result",
                    "tool_use_id": "s1",
                    "content": {
                        "type": "tool_search_tool_search_result",
                        "tool_references": [{"type": "tool_reference", "tool_name": "lookup"}],
                    },
                }
            ],
        }
    ]
    assert unbilled_deferred_tool_names(tools, history) == {"lookup"}
    search = {"name": "tool_search_tool_regex", "type": "tool_search_tool_regex_20251119"}
    assert unbilled_deferred_tool_names([search, *tools], history) == frozenset()


# ── un-deferring a client-deferred tool puts its schema on the bill ──────────


class _FoldAndUndefer:
    """Folds the conversation and un-defers every deferred tool, in place."""

    name = savings_source = "fold"
    stream_safe = True

    def on_request(self, ctx: TurnContext) -> None:
        ctx.messages = [{"role": "user", "content": "folded"}]
        for tool in ctx.tools:
            tool.pop("defer_loading", None)


def _hook_ledger(tags: dict) -> int:
    from headroom.proxy.savings_attribution import from_tags

    return sum(e["tokens"] for e in from_tags(tags) if e["source"] == "fold")


@pytest.mark.parametrize("schema_size", [16_000, 400])
def test_undeferring_a_client_deferred_tool_is_netted_on_the_headline(
    monkeypatch, schema_size: int
) -> None:
    # The client deferred `later` and no tool_reference loaded it, so it was not
    # billed; the hook folds ~1,000 message tokens and un-defers it, which puts
    # its schema on the bill. Booked: the fold less that schema, never below 0.
    from headroom.proxy.tool_schema_savings_policy import headline_tokens_saved

    register_turn_hook(_FoldAndUndefer())
    outcome, upstream = _send_outcome(
        monkeypatch,
        {
            "messages": [{"role": "user", "content": "word " * 1_000}],
            "tools": [_tool("keep"), {**_tool("later", schema_size), "defer_loading": True}],
        },
    )
    assert "defer_loading" not in upstream["tools"][1]  # the hook did run
    assert "tool_search_deferred_tokens" not in outcome.tags
    headline = headline_tokens_saved(outcome.tokens_saved, outcome.tags)
    growth = _count_tools([_tool("keep"), _tool("later", schema_size)]) - _count_tools(
        [_tool("keep")]
    )
    from headroom.tokenizers import get_tokenizer

    count = get_tokenizer("claude-sonnet-4-5").count_messages
    fold = count([{"role": "user", "content": "word " * 1_000}]) - count(
        [{"role": "user", "content": "folded"}]
    )
    assert headline == max(0, fold - growth)
    assert (headline == 0) == (schema_size > 1_000)
    assert headline == _hook_ledger(outcome.tags)


def test_undeferring_a_proxy_deferred_tool_is_debited_from_its_credit_once(monkeypatch) -> None:
    # The built-in deferral booked 14 tools; the hook folds and un-defers one.
    # That tool's share leaves the credit, and the fold is booked whole: its
    # schema is not charged a second time against the fold.
    from headroom.proxy.tool_schema_savings_policy import headline_tokens_saved

    monkeypatch.setenv("HEADROOM_TOOL_SEARCH", "1")

    class _FoldAndUndeferFirst(_FoldAndUndefer):
        def on_request(self, ctx: TurnContext) -> None:
            ctx.messages = [{"role": "user", "content": "folded"}]
            for tool in ctx.tools:
                if tool.get("name") == "mcp__srv__tool_0":
                    tool.pop("defer_loading", None)

    register_turn_hook(_FoldAndUndeferFirst())
    tools = [
        {
            "name": f"mcp__srv__tool_{i}",
            "description": "Look things up. " * 30,
            "input_schema": {"type": "object"},
        }
        for i in range(14)
    ]
    outcome, _ = _send_outcome(
        monkeypatch, {"messages": [{"role": "user", "content": "word " * 1_000}], "tools": tools}
    )
    tags = outcome.tags
    assert tags.get("tool_search_mode") == "headroom"
    still = [{**t, "defer_loading": True} for t in tools[1:]]
    assert tags["tool_search_deferred_tokens"] == _count_tools(still)
    assert outcome.tokens_saved == outcome.original_tokens - outcome.optimized_tokens > 0
    assert _hook_ledger(tags) == outcome.tokens_saved
    assert headline_tokens_saved(outcome.tokens_saved, tags) == (
        outcome.tokens_saved + tags["tool_search_deferred_tokens"]
    )


def test_steering_comes_off_the_hook_ledger_row_with_its_tag(monkeypatch) -> None:
    # The steering block is sent after the hooks booked their rows. Debiting
    # only the tag left /stats by-source above the headline.
    from headroom.proxy.savings_attribution import from_tags
    from headroom.proxy.tool_schema_savings_policy import headline_tokens_saved

    monkeypatch.setenv("HEADROOM_OUTPUT_SHAPER", "1")
    monkeypatch.setenv("HEADROOM_OUTPUT_HOLDOUT", "0")
    register_turn_hook(_DropResident())
    outcome, _ = _send_outcome(
        monkeypatch,
        {
            "system": "You are terse.",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [_tool("keep"), _tool("victim")],
        },
    )
    headline = headline_tokens_saved(outcome.tokens_saved, outcome.tags)
    assert 0 < headline < _resident_saving()  # steering cost was netted
    assert sum(r["tokens"] for r in from_tags(outcome.tags) if r["realized"]) == headline


class _ShortenMessage:
    """Replaces the user's message: a message-side saving, no tool or system part."""

    name = savings_source = "message_trim"
    stream_safe = True

    def on_request(self, ctx: TurnContext) -> None:
        ctx.messages = [{"role": "user", "content": "short"}]


def test_steering_comes_off_a_message_only_hook_row(monkeypatch) -> None:
    # With no tool or system credit the steering cost comes out of the message
    # saving; the hook's row must lose it too, or by-source tops the headline.
    from headroom.proxy.savings_attribution import from_tags
    from headroom.proxy.tool_schema_savings_policy import headline_tokens_saved

    monkeypatch.setenv("HEADROOM_OUTPUT_SHAPER", "1")
    monkeypatch.setenv("HEADROOM_OUTPUT_HOLDOUT", "0")
    register_turn_hook(_ShortenMessage())
    outcome, upstream = _send_outcome(
        monkeypatch, {"messages": [{"role": "user", "content": "some words " * 400}]}
    )
    assert upstream["messages"] == [{"role": "user", "content": "short"}]
    headline = headline_tokens_saved(outcome.tokens_saved, outcome.tags)
    (row,) = from_tags(outcome.tags)
    assert row["tokens"] == headline > 0


def test_steering_comes_off_a_message_only_hook_row_beside_a_deferral_credit(monkeypatch) -> None:
    # Reviewer's case: tool search books a 14-tool deferral credit on its own
    # (estimated) row, and the hook's message saving pays for the steering
    # block. The credit is on the headline but not on a realized row, so it
    # must not hide the hook row's share of the steering cost.
    from headroom.proxy.savings_attribution import from_tags
    from headroom.proxy.tool_schema_savings_policy import headline_tokens_saved

    monkeypatch.setenv("HEADROOM_TOOL_SEARCH", "1")
    monkeypatch.setenv("HEADROOM_OUTPUT_SHAPER", "1")
    monkeypatch.setenv("HEADROOM_OUTPUT_HOLDOUT", "0")
    register_turn_hook(_ShortenMessage())
    tools = [
        {
            "name": f"mcp__srv__tool_{i}",
            "description": "Look things up. " * 30,
            "input_schema": {"type": "object"},
        }
        for i in range(14)
    ]
    outcome, upstream = _send_outcome(
        monkeypatch,
        {"messages": [{"role": "user", "content": "some words " * 400}], "tools": tools},
    )
    tags = outcome.tags
    assert upstream["messages"] == [{"role": "user", "content": "short"}]
    assert tags.get("tool_search_mode") == "headroom"
    credit = tags["tool_search_deferred_tokens"]
    rows = from_tags(tags)
    (hook_row,) = [r for r in rows if r["source"] == "message_trim"]
    (deferral_row,) = [r for r in rows if r["source"] == "tool_search"]
    headline = headline_tokens_saved(outcome.tokens_saved, tags)
    assert deferral_row["tokens"] == credit > 0
    assert hook_row["tokens"] == outcome.tokens_saved > 0
    assert hook_row["details"]["proxy_cost_tokens"] > 0  # the steering block
    assert headline == hook_row["tokens"] + deferral_row["tokens"]


def test_steering_on_a_first_turn_comes_off_the_dashboard_saving(monkeypatch) -> None:
    # The cost tracker books the conversation's running reduction; on a first
    # turn that is all of it, so it must be net of the steering block too.
    from headroom.proxy.conversation_savings import reset_conversation_savings

    monkeypatch.setenv("HEADROOM_OUTPUT_SHAPER", "1")
    monkeypatch.setenv("HEADROOM_OUTPUT_HOLDOUT", "0")
    reset_conversation_savings()
    register_turn_hook(_ShortenMessage())
    booked: list = []
    outcome, upstream = _send_outcome(
        monkeypatch,
        {
            "system": "You are terse.",
            "messages": [{"role": "user", "content": "some words " * 400}],
        },
        booked=booked,
    )
    reset_conversation_savings()
    assert any(str(t).startswith("output_shaper:") for t in outcome.transforms_applied)
    assert outcome.conversation_key
    net = outcome.original_tokens - outcome.optimized_tokens
    assert booked == [net] and net > 0
    assert outcome.conversation_tokens_saved == net


def test_copilot_ignores_route_advice_when_counting_deferred_tools(monkeypatch) -> None:
    # Dispatch ignores cross-provider advice on Copilot, so the deferred tool
    # stays unloaded upstream: condensing it saves nothing on the bill.
    from types import SimpleNamespace

    from headroom.proxy import route_advice
    from headroom.proxy.handlers import anthropic as anthropic_handler

    async def _copilot_auth(headers, *, url):  # noqa: ANN001, ANN202
        return headers

    def _no_build(_self, provider):  # noqa: ANN001, ANN202
        return SimpleNamespace(name=f"translated-{provider}")

    monkeypatch.setattr(anthropic_handler, "apply_copilot_api_auth", _copilot_auth)
    monkeypatch.setattr(route_advice.BackendResolver, "_build", _no_build)
    monkeypatch.setattr(
        route_advice,
        "advice_from",
        lambda _request: route_advice.RouteAdvice(model="gpt-5-mini", provider="openai"),
    )
    register_turn_hook(_CondenseDeferred())
    tags, upstream = _send(
        monkeypatch,
        {
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [_tool("keep"), {**_tool("later"), "defer_loading": True}],
        },
        upstream="https://api.githubcopilot.com",
    )
    assert upstream["tools"][1] == {**_tool("later"), "defer_loading": True, "description": "short"}
    assert tags.get("turn_hook_tools_saved_tokens", 0) == 0
