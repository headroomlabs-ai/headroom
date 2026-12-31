"""Executable parity matrix: the proxy door vs the ``/v1/compress`` door.

One scripted 3-turn conversation per wire shape (Anthropic with
``cache_control``, OpenAI chat, OpenAI Responses) runs through each door in
three modes: stateless, session, and session plus a registered (fold-only) turn
hook. Both doors talk to a :class:`FakeProvider` with the prefix-cache emulator
on, so the cache effect of what each door forwards is measured, not assumed.

Passing cells are ordinary tests. Every known gap (ids from the gateway parity
plan, section 6b) is one ``xfail(strict=True)`` test asserting the DESIRED
behaviour of ``/v1/compress``: fixing the gap turns it into an unexpected pass,
which strict mode reports, so the marker must be removed with the fix.

The chat/session cell overlaps ``test_parity_proxy_vs_gateway.py`` on purpose:
that test pins the outcome numbers (provider usage, cache reads, tokens_saved)
against scripted usage; this matrix measures cache-read share and prefix
stability from the emulator, which scripted usage cannot show.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
import respx

from tests.gateway import fold_only_hook
from tests.gateway.conftest import LOOPBACK, compress, proxy_config
from tests.gateway.fake_gateway import FakeGateway
from tests.gateway.fake_provider import (
    ANTHROPIC_MESSAGES_PATH,
    OPENAI_CHAT_PATH,
    OPENAI_RESPONSES_PATH,
    FakeProvider,
    has_cache_control,
    strip_cache_control,
)
from tests.gateway.samples import (
    SYSTEM_PROMPT,
    anthropic_tool_history,
    anthropic_tools,
    big_tool_history,
    canonical,
    openai_tools,
)

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from headroom.proxy.server import create_app  # noqa: E402

CLAUDE = "claude-sonnet-4-5"
CC = {"type": "ephemeral"}
UPSTREAM = {
    ANTHROPIC_MESSAGES_PATH: "https://api.anthropic.com/v1/messages",
    OPENAI_CHAT_PATH: "https://api.openai.com/v1/chat/completions",
    OPENAI_RESPONSES_PATH: "https://api.openai.com/v1/responses",
}
PROXY_HEADERS = {
    ANTHROPIC_MESSAGES_PATH: {"x-api-key": "sk-ant-test", "anthropic-version": "2023-06-01"},
    OPENAI_CHAT_PATH: {"authorization": "Bearer sk-test"},
    OPENAI_RESPONSES_PATH: {"authorization": "Bearer sk-test"},
}


# --------------------------------------------------------------------------- #
# Workloads: three client turns per wire shape                                 #
# --------------------------------------------------------------------------- #


def _user(text: str) -> dict[str, Any]:
    return {"role": "user", "content": [{"type": "text", "text": text, "cache_control": CC}]}


def _anthropic_history() -> list[dict[str, Any]]:
    """``anthropic_tool_history`` carrying the same tool output as the other shapes."""
    history = anthropic_tool_history()
    history[-1]["content"][-1]["content"] = big_tool_history()[2]["content"]
    return history


def anthropic_turns() -> list[dict[str, Any]]:
    """Claude Code's pattern: the breakpoint rides the newest user block."""
    history = _anthropic_history()
    history[-1]["content"][-1]["cache_control"] = CC
    t2 = [*_anthropic_history(), {"role": "assistant", "content": "Listed."}, _user("Sort.")]
    t3 = [*t2[:-1], {**t2[-1], "content": [{"type": "text", "text": "Sort."}]}]
    t3 += [{"role": "assistant", "content": "Sorted."}, _user("Top 3?")]
    base = {"model": CLAUDE, "system": SYSTEM_PROMPT, "tools": anthropic_tools(), "max_tokens": 64}
    return [{**base, "messages": m} for m in (history, t2, t3)]


def chat_turns() -> list[dict[str, Any]]:
    t1 = big_tool_history()
    t2 = [*t1, {"role": "assistant", "content": "Listed."}, {"role": "user", "content": "Sort."}]
    t3 = [*t2, {"role": "assistant", "content": "Sorted."}, {"role": "user", "content": "Top 3?"}]
    return [{"model": "gpt-4o", "messages": m, "tools": openai_tools()} for m in (t1, t2, t3)]


def responses_turns() -> list[dict[str, Any]]:
    output = big_tool_history()[2]["content"]
    t1 = [
        {"type": "message", "role": "user", "content": "Get items"},
        {"type": "function_call", "call_id": "c1", "name": "get_items", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": output},
    ]
    t2 = [*t1, _resp_msg("assistant", "Listed."), _resp_msg("user", "Sort.")]
    t3 = [*t2, _resp_msg("assistant", "Sorted."), _resp_msg("user", "Top 3?")]
    tools = [{"type": "function", **t["function"]} for t in openai_tools()]
    base = {"model": "gpt-4o", "instructions": SYSTEM_PROMPT, "tools": tools, "stream": False}
    return [{**base, "input": items} for items in (t1, t2, t3)]


def _resp_msg(role: str, text: str) -> dict[str, Any]:
    kind = "output_text" if role == "assistant" else "input_text"
    return {"type": "message", "role": role, "content": [{"type": kind, "text": text}]}


WORKLOADS = {
    ANTHROPIC_MESSAGES_PATH: anthropic_turns,
    OPENAI_CHAT_PATH: chat_turns,
    OPENAI_RESPONSES_PATH: responses_turns,
}


# --------------------------------------------------------------------------- #
# Doors                                                                        #
# --------------------------------------------------------------------------- #


@dataclass
class DoorRun:
    """Per turn: provider-bound body, emulated cache read share, labels, tokens_after."""

    bodies: list[dict[str, Any]] = field(default_factory=list)
    read_share: list[float] = field(default_factory=list)
    transforms: list[list[str]] = field(default_factory=list)
    tokens_after: list[int] = field(default_factory=list)


@pytest.fixture
def app_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    # CCR off: the proxy would otherwise inject headroom_retrieve, which the
    # marker-free /v1/compress default never does.
    config = proxy_config(
        ccr_inject_tool=False,
        ccr_inject_marker=False,
        ccr_handle_responses=False,
        ccr_context_tracking=False,
    )
    with TestClient(create_app(config), base_url="http://127.0.0.1", client=LOOPBACK) as client:
        yield client


def run_proxy_door(
    client: TestClient, path: str, session: str | None, outcomes: list[Any]
) -> DoorRun:
    """``outcomes``: the ``outcome_spy`` list attached to ``client``."""
    provider = FakeProvider(prefix_cache=True)
    del outcomes[:]

    def _bridge(request: httpx.Request) -> httpx.Response:
        reply = provider.handle(path, json.loads(request.content), dict(request.headers))
        return httpx.Response(reply.status, content=reply.content, headers=reply.headers)

    headers = dict(PROXY_HEADERS[path])
    if session is not None:
        headers["x-headroom-session-id"] = session
    with respx.mock(assert_all_called=False) as router:
        router.post(UPSTREAM[path]).mock(side_effect=_bridge)
        for body in WORKLOADS[path]():
            resp = client.post(path, json=body, headers=headers)
            assert resp.status_code == 200, resp.text
    run = DoorRun(bodies=[c.body for c in provider.calls])
    assert provider.cache is not None
    run.read_share = [u.read_share for u in provider.cache.log]
    run.transforms = [list(o.transforms_applied) for o in outcomes]
    run.tokens_after = [o.optimized_tokens for o in outcomes]
    return run


def run_gateway_door(client: TestClient, path: str, session: str | None) -> DoorRun:
    provider = FakeProvider(prefix_cache=True)
    with TestClient(provider.app) as provider_client:
        # A stateless cell declares no affinity: with it, /v1/compress derives
        # a session, and the cell would test the session door twice.
        gateway = FakeGateway(
            client,
            provider_client,
            can_redrive=True,
            can_relay_response=True,
            session_affinity=session is not None,
            provider_path=path,
        )
        for body in WORKLOADS[path]():
            result = gateway.turn(body, session, headers=PROXY_HEADERS[path])
            assert result.path == "proxy", (result.path, result.fail_open_reason)
            if session is None:
                assert "session" not in result.compress_response, result.compress_response
    run = DoorRun(bodies=[c.body for c in provider.calls])
    assert provider.cache is not None
    run.read_share = [u.read_share for u in provider.cache.log]
    run.transforms = [list(t.compress_response["transforms_applied"]) for t in gateway.turns]
    run.tokens_after = [int(t.compress_response["tokens_after"]) for t in gateway.turns]
    return run


def _items(path: str, body: dict[str, Any]) -> list[Any]:
    return list(body.get("input" if path == OPENAI_RESPONSES_PATH else "messages") or [])


def tail_chars(path: str, body: dict[str, Any]) -> int:
    """Size of the big tool output (item 2 in every workload) as forwarded."""
    item = _items(path, body)[2]
    if path == OPENAI_RESPONSES_PATH:
        return len(item["output"])
    content = item["content"]
    return len(content if isinstance(content, str) else content[-1]["content"])


def prefix_stable(path: str, run: DoorRun) -> bool:
    """Every turn forwards the previous turn's items unchanged (markers ignored)."""
    for prev, nxt in zip(run.bodies, run.bodies[1:]):
        before, after = _items(path, prev), _items(path, nxt)
        if canonical(strip_cache_control(after[: len(before)])) != canonical(
            strip_cache_control(before)
        ):
            return False
    return True


MODES = {"stateless": None, "session": "matrix", "session+hook": "matrix-hook"}


# --------------------------------------------------------------------------- #
# The matrix                                                                   #
# --------------------------------------------------------------------------- #

# Known gap: an Anthropic gateway turn with no session identity (no Claude
# Code header, no declared affinity, no session id) forwards the marked tail
# raw and compresses it on the next turn, which busts the prompt cache. The
# proxy door keys a tracker per conversation without being told; the gateway
# door needs the gateway to declare affinity or pass the header (GW-201/202).
_STATELESS_ANTHROPIC_GAP = pytest.mark.xfail(
    strict=True, reason="stateless Anthropic gateway turns are not cache-stable without identity"
)
CELLS = [
    pytest.param(
        p,
        m,
        marks=_STATELESS_ANTHROPIC_GAP if (p, m) == (ANTHROPIC_MESSAGES_PATH, "stateless") else (),
    )
    for p in WORKLOADS
    for m in MODES
]
# Same bytes, different counting: chat runs ~71 tokens apart in every mode
# (tokenizer scale and tool accounting differ per door; see the 1:1 parity test).
TOKENS_TOLERANCE_ABS = 96
TOKENS_TOLERANCE_REL = 0.10


def _labelled(transforms: list[str], needle: str) -> bool:
    return any(needle in str(t) for t in transforms)


def _sorted_tools(body: dict[str, Any]) -> str:
    # The proxy sorts Anthropic tools by name and /v1/compress keeps client
    # order: compared as a set here, reported as a separate divergence.
    return canonical(sorted(body.get("tools") or [], key=canonical))


@pytest.mark.parametrize(("path", "mode"), CELLS)
def test_doors_forward_the_same_cache_stable_turns(app_client, outcome_spy, path, mode) -> None:
    if mode == "session+hook":
        fold_only_hook.register()
    proxy = run_proxy_door(app_client, path, MODES[mode], outcome_spy(app_client))
    gateway = run_gateway_door(app_client, path, MODES[mode])
    raw_tail = tail_chars(path, WORKLOADS[path]()[0])

    for run in (proxy, gateway):
        assert prefix_stable(path, run)
        assert all(share >= 0.9 for share in run.read_share[1:]), run.read_share
        # Compression really happened on turn 1, not just a label.
        assert tail_chars(path, run.bodies[0]) < raw_tail // 2, run.transforms[0]
        assert all(_labelled(t, "tool_schema_compaction") for t in run.transforms)
        if mode == "session+hook":
            assert _labelled(run.transforms[0], "turn_hook"), run.transforms[0]

    for turn, (p, g) in enumerate(zip(proxy.bodies, gateway.bodies), start=1):
        assert _sorted_tools(p) == _sorted_tools(g), f"turn {turn}: tools differ"
        # Responses + hook: the proxy hands hooks native input items, the
        # compress door the chat view, so a role-keyed hook folds on one door only.
        if not (path == OPENAI_RESPONSES_PATH and mode == "session+hook"):
            assert canonical(_items(path, p)) == canonical(_items(path, g)), f"turn {turn}"

    # The Responses proxy outcome does not carry optimized_tokens; compare the rest.
    if path != OPENAI_RESPONSES_PATH:
        for p_after, g_after in zip(proxy.tokens_after, gateway.tokens_after):
            assert abs(p_after - g_after) <= max(
                TOKENS_TOLERANCE_ABS, TOKENS_TOLERANCE_REL * p_after
            )


# --------------------------------------------------------------------------- #
# Known gaps: one strict xfail each, asserting the DESIRED /v1/compress result  #
# --------------------------------------------------------------------------- #


def _anthropic_body(**extra: Any) -> dict[str, Any]:
    return {**anthropic_turns()[0], "gateway": {"can_relay_response": True}, **extra}


def _spy_pipeline(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    from headroom.transforms.pipeline import TransformPipeline

    seen: list[dict[str, Any]] = []
    original = TransformPipeline.apply

    def _apply(self: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(TransformPipeline, "apply", _apply)
    return seen


def test_gw201_claude_code_session_header_starts_a_session(app_client) -> None:
    resp = compress(app_client, _anthropic_body(), headers={"x-claude-code-session-id": "cc-1"})
    assert resp.status_code == 200, resp.text
    assert "session" in resp.json()


def test_gw202_stateless_affinity_turn_compresses_the_marked_tail(app_client, outcome_spy) -> None:
    path = ANTHROPIC_MESSAGES_PATH
    proxy_tail = tail_chars(
        path, run_proxy_door(app_client, path, None, outcome_spy(app_client)).bodies[0]
    )
    sent = _anthropic_body(gateway={"session_affinity": True, "can_relay_response": True})
    assert proxy_tail < tail_chars(path, sent) // 2  # the proxy door compresses it
    assert tail_chars(path, compress(app_client, sent).json()["body"]) == proxy_tail


def test_gw203_pipeline_gets_the_user_query(app_client, monkeypatch) -> None:
    # Session turns only: a stateless turn would recompress older tool output
    # under each turn's new question and rewrite the cached prefix.
    seen = _spy_pipeline(monkeypatch)
    for gateway in ({"session_affinity": True}, {}):
        assert compress(app_client, {**chat_turns()[1], "gateway": gateway}).status_code == 200
    assert [kwargs.get("context") for kwargs in seen] == ["Sort.", None]


def test_gw204_pipeline_gets_idle_and_cache_ttl(app_client, monkeypatch) -> None:
    seen = _spy_pipeline(monkeypatch)
    for body in anthropic_turns()[:2]:
        sent = {**body, "config": {"session_id": "gw204"}, "gateway": {}}
        assert compress(app_client, sent).status_code == 200
    assert "idle_seconds" in seen[-1] and "cache_ttl_seconds" in seen[-1], sorted(seen[-1])


@pytest.mark.parametrize("prefix_mode", ["track", "replay"])
def test_gw205_compress_emits_input_compressed_and_pre_send(monkeypatch, prefix_mode) -> None:
    """Both prefix modes run the proxy door's send stages, and what an
    extension puts in ``event.messages`` is what the gateway gets back."""
    from headroom.pipeline import PipelineStage

    monkeypatch.setenv("HEADROOM_PREFIX_MODE", prefix_mode)
    stages: list[Any] = []

    class _NullContentNormalizer:
        # The documented PRE_SEND recipe, replacing the list rather than
        # editing it in place.
        def on_pipeline_event(self, event: Any) -> Any:
            stages.append(event.stage)
            if event.stage is PipelineStage.PRE_SEND and event.messages:
                event.messages = [
                    {**m, "content": ""}
                    if m.get("role") == "assistant" and m.get("content") is None
                    else m
                    for m in event.messages
                ]
            return event

    call = {"id": "call_1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}
    body = {
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": "List the files."},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_1", "content": "a.py\nb.py"},
        ],
        "config": {"session_id": f"gw205-{prefix_mode}"},
        "gateway": {},
    }
    config = proxy_config(
        pipeline_extensions=[_NullContentNormalizer()], discover_pipeline_extensions=False
    )
    with TestClient(create_app(config), base_url="http://127.0.0.1", client=LOOPBACK) as client:
        resp = compress(client, body)
    assert resp.status_code == 200, resp.text
    assert PipelineStage.INPUT_COMPRESSED in stages and PipelineStage.PRE_SEND in stages, stages
    assert resp.json()["body"]["messages"][1]["content"] == ""


def _unmarked_anthropic_body(**gateway: Any) -> dict[str, Any]:
    sent = {**_anthropic_body(), "messages": anthropic_tool_history()}
    sent["gateway"] = {**sent["gateway"], **gateway}
    sent["config"] = {"session_id": "gw206"}
    return sent


def test_gw206_unmarked_anthropic_body_gets_a_breakpoint(app_client) -> None:
    body = compress(app_client, _unmarked_anthropic_body(place_breakpoint=True)).json()["body"]
    assert has_cache_control([body.get("system"), body.get("tools"), body["messages"]])


def test_gw206_without_opt_in_no_breakpoint_is_added(app_client) -> None:
    """A client that sent no marker chose not to pay for cache writes (#4678)."""
    body = compress(app_client, _unmarked_anthropic_body()).json()["body"]
    assert not has_cache_control([body.get("system"), body.get("tools"), body["messages"]])


def _ccr_history() -> list[dict[str, Any]]:
    use = {"type": "tool_use", "id": "toolu_r", "name": "headroom_retrieve", "input": {"hash": "h"}}
    result = {"type": "tool_result", "tool_use_id": "toolu_r", "content": "retrieved"}
    return [
        {"role": "user", "content": "Get items"},
        {"role": "assistant", "content": [use]},
        {"role": "user", "content": [result]},
    ]


def test_gw207_ccr_retrieve_history_is_neutralized(app_client) -> None:
    body = compress(app_client, {**_anthropic_body(), "messages": _ccr_history()}).json()["body"]
    blocks = [b for m in body["messages"] if isinstance(m["content"], list) for b in m["content"]]
    # Neutralized into text, as on the chat path (its placeholder names the tool).
    assert all(b["type"] == "text" for b in blocks), blocks


def test_gw207_a_repair_on_a_later_session_turn_is_not_undone(app_client) -> None:
    """Turn 1 declares headroom_retrieve, so its call in history is valid and
    goes out as sent. Turn 2's tools drop it: the repair must neutralize the
    call even though it sits in the prefix the session already sent (the
    prefix restore used to put the 400-bound block back)."""
    retrieve = {"name": "headroom_retrieve", "input_schema": {"type": "object"}}
    turn1 = {
        **_anthropic_body(),
        "messages": _ccr_history(),
        "tools": [*anthropic_tools(), retrieve],
        "config": {"session_id": "gw207-session"},
    }
    first = compress(app_client, turn1).json()["body"]
    assert any(
        b.get("type") == "tool_use"
        for m in first["messages"]
        if isinstance(m["content"], list)
        for b in m["content"]
    )
    turn2 = {
        **turn1,
        "messages": [
            *_ccr_history(),
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "next"},
        ],
        "tools": anthropic_tools(),
    }
    body = compress(app_client, turn2).json()["body"]
    blocks = [b for m in body["messages"] if isinstance(m["content"], list) for b in m["content"]]
    assert all(b["type"] == "text" for b in blocks), blocks


def test_gw207_a_reference_to_a_tool_dropped_on_a_later_turn_is_removed(app_client) -> None:
    """Turn 1 loads ``lookup`` through a client-side tool search; turn 2's
    tools no longer declare it. The ``tool_reference`` in the already-sent
    prefix must go, or Anthropic rejects the request."""
    lookup = {"name": "lookup", "input_schema": {"type": "object"}}
    search = {"type": "tool_use", "id": "toolu_s", "name": "find_tools", "input": {"q": "x"}}
    found = {
        "type": "tool_result",
        "tool_use_id": "toolu_s",
        "content": [{"type": "tool_reference", "tool_name": "lookup"}],
    }
    history = [
        {"role": "user", "content": "find a tool"},
        {"role": "assistant", "content": [search]},
        {"role": "user", "content": [found]},
    ]
    tools = [*anthropic_tools(), {"name": "find_tools", "input_schema": {"type": "object"}}]
    turn1 = {
        **_anthropic_body(),
        "messages": history,
        "tools": [*tools, lookup],
        "config": {"session_id": "gw207-ref"},
    }
    assert "tool_reference" in json.dumps(compress(app_client, turn1).json()["body"]["messages"])
    turn2 = {
        **turn1,
        "messages": [
            *history,
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "next"},
        ],
        "tools": tools,
    }
    body = compress(app_client, turn2).json()["body"]
    assert "tool_reference" not in json.dumps(body["messages"])


def test_gw207_reference_to_a_typed_search_tool_is_dropped(app_client) -> None:
    search = {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}
    poison = {"type": "tool_reference", "name": "tool_search_tool_regex"}
    sent = {**_anthropic_body(), "tools": [search, poison, *anthropic_tools()]}
    tools = compress(app_client, sent).json()["body"]["tools"]
    assert poison not in tools
    assert search in tools and len(tools) == len(sent["tools"]) - 1


def test_gw208_responses_body_is_steered(make_headroom_client, monkeypatch) -> None:
    from headroom.proxy.output_verbosity_policy import STEERING_SENTINEL

    monkeypatch.setenv("HEADROOM_OUTPUT_SHAPER", "1")
    client = make_headroom_client()
    body = compress(client, {**responses_turns()[0], "gateway": {}}).json()["body"]
    assert STEERING_SENTINEL in json.dumps(body.get("instructions"))


def test_gw209_optimize_false_forwards_untouched(app_client) -> None:
    sent = {**chat_turns()[0], "config": {"optimize": False}, "gateway": {}}
    data = compress(app_client, sent).json()
    assert data["transforms_applied"] == [] and data["body"]["messages"] == sent["messages"]


def test_gw209_passthrough_header_forwards_untouched(app_client) -> None:
    sent = {**chat_turns()[0], "gateway": {}}
    data = compress(app_client, sent, headers={"x-headroom-mode": "passthrough"}).json()
    assert data["transforms_applied"] == [] and data["body"]["messages"] == sent["messages"]


def test_gw210_many_anthropic_tools_get_deferred(app_client) -> None:
    tools = [
        {"name": f"mcp__svc__tool_{i:02d}", "description": f"Tool {i}.", "input_schema": {}}
        for i in range(20)
    ]
    # Core defers only when the gateway names a first-party Anthropic upstream.
    gateway = {"can_relay_response": True, "upstream": {"provider": "anthropic"}}
    body = compress(app_client, _anthropic_body(tools=tools, gateway=gateway)).json()["body"]
    assert any(t.get("defer_loading") for t in body["tools"])
    names = {t.get("name") for t in body["tools"]}
    assert {t["name"] for t in tools} <= names  # deferred, never dropped


class _IdleRedriveHook:
    """Non-stream-safe and has ``on_response``, declares per-turn re-drive,
    and never asks for one."""

    name = "idle_redrive"
    stream_safe = False
    declares_redrive = True

    def on_request(self, ctx: Any) -> None:
        return None

    async def on_response(self, ctx: Any, response: Any, call_model: Any) -> None:
        return None


def test_gw107_turn_no_hook_will_redrive_carries_no_redrive(app_client) -> None:
    from headroom.proxy.turn_hooks import register_turn_hook

    register_turn_hook(_IdleRedriveHook())
    sent = {**chat_turns()[0], "gateway": {"can_redrive": True, "can_relay_response": True}}
    sent["config"] = {"session_id": "gw107"}
    assert "redrive" not in compress(app_client, sent).json()["obligations"]


def test_gw108_session_outcomes_carry_a_conversation_key(app_client, outcome_spy) -> None:
    outcomes = outcome_spy(app_client)
    run_gateway_door(app_client, OPENAI_RESPONSES_PATH, "gw108")
    assert len(outcomes) == 3
    assert outcomes[-1].conversation_key is not None
