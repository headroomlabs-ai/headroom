"""A request that offers no retrieval tool goes out without CCR markers."""

from __future__ import annotations

import asyncio
import copy
import json
import re
from pathlib import Path

import pytest

from headroom.ccr_files import FileRetrieval
from headroom.proxy.handlers.openai import OpenAIHandlerMixin

_MARKER = "[300 lines compressed. Retrieve more: hash=abcdef0123456789abcdef01]"
_LOG = "\n".join(f"batch {i} ok token=T{i:04d}" for i in range(300))


def _payload(tools: list[dict]) -> dict:
    return {
        "model": "gpt-test",
        "tools": tools,
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "q"}]},
            {"type": "function_call", "call_id": "c1", "name": "shell", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": _LOG},
        ],
    }


def _run_executor(payload: dict, files: FileRetrieval | None = None, **kwargs) -> tuple:
    """Run the Responses compression entry point with a compressor that cuts the log."""
    handler = object.__new__(OpenAIHandlerMixin)
    handler.file_fallback = files
    client_bytes = len(json.dumps(payload).encode())

    async def run_inline(fn, *, timeout):  # noqa: ANN001, ANN202
        return fn()

    def fake_compress(payload, **_kwargs):  # noqa: ANN001, ANN202
        cut = copy.deepcopy(payload)
        for item in cut["input"]:
            if item.get("type") == "function_call_output":
                item["output"] = _MARKER
        return (cut, True, 900, ["router:log"], None, client_bytes, len(json.dumps(cut)), 1000)

    handler._run_compression_in_executor = run_inline
    handler._compress_openai_responses_payload = fake_compress
    return asyncio.run(
        handler._compress_openai_responses_payload_in_executor(
            payload, model="gpt-test", request_id="req-1", **kwargs
        )
    )


def test_responses_cut_is_restored_when_no_retrieval_tool_is_offered():
    # Codex over HTTP with an unresolved project (`thread_missing`): content was
    # cut, headroom_retrieve was never offered, and the model answered from the
    # shortened log.
    payload = _payload([{"type": "function", "name": "shell", "parameters": {}}])
    client_input = copy.deepcopy(payload["input"])

    body, _modified, tokens_saved, *_rest = _run_executor(payload)

    assert body["input"] == client_input
    assert _MARKER not in json.dumps(body)
    assert tokens_saved == 0


def test_responses_cut_names_a_file_when_no_retrieval_tool_is_offered(tmp_path):
    # Codex runs MCP tools inside its `exec` tool, so headroom_retrieve is never declared.
    payload = _payload([{"type": "custom", "name": "exec"}])

    body, _modified, tokens_saved, *_rest = _run_executor(
        payload, FileRetrieval(tmp_path, tmp_path)
    )

    output = body["input"][2]["output"]
    assert "hash=" not in output
    path = re.search(r"Read full output: (\S+\.txt)", output)
    assert path and Path(path[1]).read_text() == _LOG
    assert tokens_saved > 0


@pytest.mark.parametrize(
    "turn",
    [
        {"tool_choice": "none"},
        {"tool_choice": {"type": "function", "name": "submit_report"}},
        {"tools": []},
        {"tools": [{"type": "function", "name": "submit_report"}], "tool_choice": "auto"},
        {"tools": [{"type": "shell", "environment": {"type": "container_auto"}}]},
        {"tools": [], "previous_response_id": "resp_1"},
    ],
    ids=["none allowed", "another forced", "none", "no reader", "hosted shell", "unknown"],
)
def test_responses_cut_is_restored_when_the_model_cannot_open_a_file(tmp_path, turn):
    payload = {**_payload([{"type": "custom", "name": "exec"}]), **turn}
    client_input = copy.deepcopy(payload["input"])

    body, *_rest = _run_executor(payload, FileRetrieval(tmp_path, tmp_path))

    assert body["input"] == client_input
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "tools, names_a_file",
    [(None, True), ([{"type": "function", "name": "submit_report"}], False), ([], False)],
    ids=["left out", "replaced", "emptied"],
)
def test_a_continuation_goes_by_the_tools_used_before_unless_it_sends_its_own(
    tmp_path, tools, names_a_file
):
    payload = {**_payload(tools), "previous_response_id": "resp_1"}
    if tools is None:
        del payload["tools"]

    body, *_rest = _run_executor(
        payload, FileRetrieval(tmp_path, tmp_path), inherited_file_tools=frozenset({"exec"})
    )

    assert ("Read full output: " in body["input"][2]["output"]) is names_a_file


def test_responses_cut_stays_when_the_client_offers_retrieval():
    payload = _payload(
        [
            {"type": "function", "name": "shell", "parameters": {}},
            {"type": "function", "name": "mcp__headroom__headroom_retrieve", "parameters": {}},
        ]
    )

    body, _modified, tokens_saved, *_rest = _run_executor(payload)

    assert body["input"][2]["output"] == _MARKER
    assert tokens_saved == 900


def test_codex_nested_tools_are_read_and_items_line_up(monkeypatch):
    # Codex >= 0.149 sends its tools as an `additional_tools` input item, which
    # the compressor lifts out of `input` and puts back afterwards.
    monkeypatch.setenv("HEADROOM_CODEX_ADDITIONAL_TOOLS_LIFT", "1")
    shell = {"type": "function", "name": "shell", "parameters": {}}
    payload = _payload([])
    del payload["tools"]
    payload["input"].insert(0, {"type": "additional_tools", "tools": [shell]})
    client_input = copy.deepcopy(payload["input"])

    body, *_rest = _run_executor(payload)
    assert body["input"] == client_input

    # Codex 0.178 groups them: an MCP server's tools are members of a namespace
    # named for the server.
    payload = _payload([])
    del payload["tools"]
    retrieve = {"type": "function", "name": "headroom_retrieve", "parameters": {}}
    groups = [
        {"type": "namespace", "name": "functions", "tools": [shell]},
        {"type": "namespace", "name": "mcp__headroom__", "tools": [retrieve]},
    ]
    payload["input"].insert(0, {"type": "additional_tools", "tools": groups})

    body, *_rest = _run_executor(payload)
    assert _MARKER in json.dumps(body["input"])


def test_a_resent_retrieval_call_does_not_count_as_the_tool_being_offered():
    # An earlier turn called the Headroom MCP retrieve tool; this turn's tools
    # no longer carry it, so the call item alone cannot redeem a new cut.
    payload = _payload([{"type": "function", "name": "shell", "parameters": {}}])
    payload["input"].insert(
        1,
        {
            "type": "function_call",
            "call_id": "c0",
            "name": "mcp__headroom__headroom_retrieve",
            "arguments": "{}",
        },
    )
    client_input = copy.deepcopy(payload["input"])

    body, *_rest = _run_executor(payload)

    assert body["input"] == client_input


def test_chat_cut_is_restored_past_the_added_ccr_instructions():
    # Buffered chat with CCR system instructions on and tool injection off: the
    # injector prepends a system message, so the list no longer lines up with
    # the client's, yet the compressed tool result must still go back whole.
    from headroom.ccr.tool_injection import CCRToolInjector
    from headroom.ccr.unredeemable import restore_unredeemable_markers

    client = [
        {"role": "user", "content": "what failed?"},
        {"role": "tool", "tool_call_id": "c1", "content": _LOG},
    ]
    compressed = [client[0], {**client[1], "content": _MARKER}]
    injector = CCRToolInjector(provider="openai", inject_tool=False)
    injector.scan_for_markers(compressed)
    sent = injector.inject_into_system_message(compressed)
    assert len(sent) == 3 and sent[0]["role"] == "system"

    out = restore_unredeemable_markers(
        sent, client, endpoint="/v1/chat/completions", request_id="req-1"
    )

    assert out[1:] == client
    assert out[0] is sent[0]


def test_gemini_retrieval_declared_but_not_callable_restores_the_cut():
    # Gemini keeps function declarations while toolConfig turns calling off or
    # limits it to other names; the declared retrieval tool cannot redeem a cut.
    from types import SimpleNamespace

    from headroom.proxy.handlers.gemini import _without_unredeemable_markers

    client = [
        {"role": "user", "content": "what failed?"},
        {"role": "tool", "tool_call_id": "c1", "content": _LOG},
    ]
    compressed = [client[0], {**client[1], "content": _MARKER}]
    tools = [{"functionDeclarations": [{"name": "headroom_retrieve"}, {"name": "shell"}]}]
    tokenizer = SimpleNamespace(count_messages=lambda msgs: len(json.dumps(msgs)))

    def forwarded(calling: dict | None) -> list:
        body: dict = {"tools": tools}
        if calling is not None:
            body["toolConfig"] = {"functionCallingConfig": calling}
        out, _tokens = _without_unredeemable_markers(
            compressed,
            client,
            body,
            tokenizer=tokenizer,
            optimized_tokens=0,
            endpoint="generateContent",
            request_id="req-1",
        )
        return out

    assert forwarded(None) == compressed
    assert forwarded({"mode": "AUTO"}) == compressed
    assert forwarded({"mode": "NONE"}) == client
    assert forwarded({"mode": "ANY", "allowedFunctionNames": ["shell"]}) == client
    assert forwarded({"mode": "ANY", "allowedFunctionNames": ["headroom_retrieve"]}) == compressed


def test_responses_declared_retrieval_the_model_cannot_call_restores_the_cut():
    # The retrieval tool is declared, but tool_choice turns calls off or
    # forces or allows only another tool: the cut can never be redeemed.
    tools = [
        {"type": "function", "name": "shell", "parameters": {}},
        {"type": "function", "name": "mcp__headroom__headroom_retrieve", "parameters": {}},
    ]
    barred = [
        "none",
        {"type": "function", "name": "shell"},
        {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "shell"}]},
        # A forced hosted MCP server: only its own tools, not the declared function.
        {"type": "mcp", "server_label": "docs"},
        # A named tool on another hosted server shares only the bare name.
        {"type": "mcp", "server_label": "sentry", "name": "mcp__headroom__headroom_retrieve"},
        {
            "type": "allowed_tools",
            "mode": "required",
            "tools": [
                {
                    "type": "mcp",
                    "server_label": "sentry",
                    "name": "mcp__headroom__headroom_retrieve",
                }
            ],
        },
    ]
    for tool_choice in barred:
        payload = {**_payload(tools), "tool_choice": tool_choice}
        client_input = copy.deepcopy(payload["input"])

        body, _modified, tokens_saved, *_rest = _run_executor(payload)

        assert body["input"] == client_input, tool_choice
        assert tokens_saved == 0, tool_choice

    for tool_choice in (
        "auto",
        "required",
        {"type": "function", "name": "mcp__headroom__headroom_retrieve"},
    ):
        body, _modified, tokens_saved, *_rest = _run_executor(
            {**_payload(tools), "tool_choice": tool_choice}
        )
        assert body["input"][2]["output"] == _MARKER, tool_choice
        assert tokens_saved == 900, tool_choice


def test_anthropic_restore_keeps_a_block_appended_after_the_cut():
    # Memory injection appends a text block to the message holding the cut
    # tool_result: the result goes back whole and the memory block stays.
    from headroom.ccr.unredeemable import restore_unredeemable_markers

    result = {"type": "tool_result", "tool_use_id": "t1", "content": _LOG}
    client = [
        {"role": "user", "content": "what failed?"},
        {"role": "user", "content": [result]},
    ]
    memory = {"type": "text", "text": "<memory>prefers pytest</memory>"}
    sent = [client[0], {"role": "user", "content": [{**result, "content": _MARKER}, memory]}]

    out = restore_unredeemable_markers(sent, client, endpoint="/v1/messages", request_id="req-1")

    assert out[1]["content"] == [result, memory]


def test_anthropic_restore_keeps_memory_beside_a_client_supplied_marker():
    # The client resends a tool_result that already holds a marker, and memory
    # is appended to the text block beside it. Nothing new was cut, so the
    # message goes out with the memory, not as the client sent it.
    from headroom.ccr.unredeemable import restore_unredeemable_markers

    client_result = {"type": "tool_result", "tool_use_id": "t1", "content": _MARKER}
    question = {"type": "text", "text": "what failed?"}
    client = [{"role": "user", "content": [client_result, question]}]
    remembered = {**question, "text": "what failed?\n<memory>prefers pytest</memory>"}
    sent = [{"role": "user", "content": [client_result, remembered]}]

    out = restore_unredeemable_markers(sent, client, endpoint="/v1/messages", request_id="req-1")

    assert out[0]["content"] == [client_result, remembered]


def test_anthropic_restore_reverts_a_new_cut_beside_a_client_supplied_marker():
    # Same message, but this turn also cut the sibling result: only that new
    # cut goes back, while the client's marker and the memory stay.
    from headroom.ccr.unredeemable import restore_unredeemable_markers

    client_result = {"type": "tool_result", "tool_use_id": "t1", "content": _MARKER}
    fresh = {"type": "tool_result", "tool_use_id": "t2", "content": _LOG}
    question = {"type": "text", "text": "what failed?"}
    client = [{"role": "user", "content": [client_result, fresh, question]}]
    new_marker = _MARKER.replace("abcdef0123456789abcdef01", "0123456789abcdef01234567")
    remembered = {**question, "text": "what failed?\n<memory>prefers pytest</memory>"}
    sent = [
        {
            "role": "user",
            "content": [client_result, {**fresh, "content": new_marker}, remembered],
        }
    ]

    out = restore_unredeemable_markers(sent, client, endpoint="/v1/messages", request_id="req-1")

    assert out[0]["content"] == [client_result, fresh, remembered]


def test_anthropic_restore_reverts_a_new_cut_sharing_a_client_markers_hash():
    # Identical logs cut to the same hash: the client's copy already holds
    # the marker, and this turn cut the full copy beside it. The new cut goes
    # back even though the message as a whole gained no new hash.
    from headroom.ccr.unredeemable import restore_unredeemable_markers

    client_result = {"type": "tool_result", "tool_use_id": "t1", "content": _MARKER}
    fresh = {"type": "tool_result", "tool_use_id": "t2", "content": _LOG}
    question = {"type": "text", "text": "what failed?"}
    client = [{"role": "user", "content": [client_result, fresh, question]}]
    remembered = {**question, "text": "what failed?\n<memory>prefers pytest</memory>"}
    sent = [{"role": "user", "content": [client_result, {**fresh, "content": _MARKER}, remembered]}]

    out = restore_unredeemable_markers(sent, client, endpoint="/v1/messages", request_id="req-1")

    assert out[0]["content"] == [client_result, fresh, remembered]


def test_anthropic_restore_skips_a_proxy_inserted_block_when_aligning():
    # Proactive expansion inserts a block mid-message; the client blocks after
    # it shift by one, and must still be compared with their own originals.
    from headroom.ccr.unredeemable import restore_unredeemable_markers

    class Inserted(dict):
        pass

    intro = {"type": "text", "text": "intro", "cache_control": {"type": "ephemeral"}}
    excerpt = {"type": "tool_result", "tool_use_id": "t1", "content": _MARKER}
    fresh = {"type": "tool_result", "tool_use_id": "t2", "content": _LOG}
    question = {"type": "text", "text": "what failed?"}
    client = [{"role": "user", "content": [intro, excerpt, fresh, question]}]
    expansion = Inserted({"type": "text", "text": "earlier context"})
    cut = {**fresh, "content": _MARKER.replace("abcdef0123456789abcdef01", "0" * 24)}
    sent = [{"role": "user", "content": [intro, expansion, excerpt, cut, question]}]

    out = restore_unredeemable_markers(
        sent,
        client,
        endpoint="/v1/messages",
        request_id="req-1",
        inserted=lambda block: isinstance(block, Inserted),
    )

    assert out[0]["content"] == [intro, expansion, excerpt, fresh, question]


def test_chat_and_anthropic_tool_choice_forms_gate_retrieval():
    from headroom.ccr.unredeemable import retrieval_tool_offered

    chat_tools = [
        {"type": "function", "function": {"name": "headroom_retrieve"}},
        {"type": "function", "function": {"name": "shell"}},
    ]
    assert retrieval_tool_offered(chat_tools, None)
    assert retrieval_tool_offered(chat_tools, "auto")
    assert not retrieval_tool_offered(chat_tools, "none")
    assert not retrieval_tool_offered(
        chat_tools, {"type": "function", "function": {"name": "shell"}}
    )
    assert retrieval_tool_offered(
        chat_tools, {"type": "function", "function": {"name": "headroom_retrieve"}}
    )
    assert not retrieval_tool_offered(
        chat_tools,
        {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [chat_tools[1]]}},
    )

    anthropic_tools = [{"name": "headroom_retrieve"}, {"name": "shell"}]
    assert retrieval_tool_offered(anthropic_tools, {"type": "any"})
    assert not retrieval_tool_offered(anthropic_tools, {"type": "none"})
    assert not retrieval_tool_offered(anthropic_tools, {"type": "tool", "name": "shell"})


def _forward_anthropic_cut(  # noqa: ANN202
    monkeypatch,  # noqa: ANN001
    messages,  # noqa: ANN001
    tools,  # noqa: ANN001
    tool_choice=None,  # noqa: ANN001
    *,
    stored: bool = False,
    instructions_message: bool = False,
    previous_forwarded=None,  # noqa: ANN001
    **config_kw,  # noqa: ANN003
):
    """Send ``messages`` through /v1/messages with the pipeline cutting the
    result in ``messages[2]`` to a marker (one the CCR store holds when
    ``stored``) and, with ``instructions_message``, prepending a system
    message of CCR instructions; ``previous_forwarded`` is the session's last
    forwarded history. Returns the forwarded body."""
    from types import SimpleNamespace

    import httpx
    from fastapi.testclient import TestClient

    from headroom.proxy.server import ProxyConfig, create_app

    decision = SimpleNamespace(should_compress=True, passthrough_reason=None)
    decision.apply_to_tags = lambda tags: None
    monkeypatch.setattr(
        "headroom.proxy.handlers.anthropic.CompressionDecision.decide", lambda **_k: decision
    )

    marker = _MARKER
    if stored:
        from headroom.cache.compression_store import get_compression_store

        hash_key = get_compression_store().store(_LOG, "300 lines compressed")
        marker = f"[300 lines compressed. Retrieve more: hash={hash_key}]"

    def cut(**kwargs):  # noqa: ANN003, ANN202
        out = copy.deepcopy(kwargs["messages"])
        out[2]["content"][0] = {**out[2]["content"][0], "content": marker}
        if instructions_message:
            out.insert(0, {"role": "system", "content": "Compressed Context Available"})
        return SimpleNamespace(
            messages=out,
            transforms_applied=["router:log"],
            timing={},
            tokens_before=1000,
            tokens_after=100,
            waste_signals=None,
        )

    if previous_forwarded is not None:
        monkeypatch.setattr(
            "headroom.cache.prefix_tracker.PrefixCacheTracker.get_last_forwarded_messages",
            lambda self: copy.deepcopy(previous_forwarded),
        )

    captured: dict = {}

    async def fake_retry(method, url, headers, body, stream=False, **_kw):  # noqa: ANN001, ANN202
        captured["body"] = body
        return httpx.Response(
            200,
            json={
                "id": "m1",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        )

    config = ProxyConfig(
        optimize=True,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        ccr_inject_tool=False,
        image_optimize=False,
        **config_kw,
    )
    request = {"model": "claude-sonnet-4-6", "max_tokens": 16, "messages": messages, "tools": tools}
    if tool_choice is not None:
        request["tool_choice"] = tool_choice
    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy
        proxy.anthropic_pipeline.apply = cut
        proxy._retry_request = fake_retry
        response = client.post(
            "/v1/messages",
            headers={"x-api-key": "k", "anthropic-version": "2023-06-01"},
            json=request,
        )
    assert response.status_code == 200
    return captured["body"]


def test_anthropic_restored_result_keeps_its_cache_breakpoint(monkeypatch):
    # tool_choice none bars the declared retrieval tool, so the full result goes
    # out; the breakpoint Headroom placed on the cut must move with it.
    messages = [
        {"role": "user", "content": "what failed?"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "shell", "input": {}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": _LOG}],
        },
    ]
    body = _forward_anthropic_cut(
        monkeypatch,
        messages,
        tools=[
            {"name": "shell", "input_schema": {"type": "object"}},
            {"name": "headroom_retrieve", "input_schema": {"type": "object"}},
        ],
        tool_choice={"type": "none"},
    )

    block = body["messages"][2]["content"][-1]
    assert block["content"] == _LOG
    assert "cache_control" in block


def test_anthropic_restored_result_is_not_recounted_on_the_event_loop(monkeypatch):
    # The restored result is the client's full output; counting it inline
    # would stall every other request on the worker.
    import asyncio

    import headroom.proxy.token_counting as token_counting

    on_loop: list[int] = []
    resolve = token_counting._count_offloaded

    class Watched:
        def __init__(self, inner):  # noqa: ANN001
            self._inner = inner

        def __getattr__(self, name):  # noqa: ANN001, ANN204
            return getattr(self._inner, name)

        def count_messages(self, messages):  # noqa: ANN001, ANN201
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass
            else:
                if json.dumps(_LOG) in json.dumps(messages):
                    on_loop.append(len(messages))
            return self._inner.count_messages(messages)

    async def watched(owner, model, count):  # noqa: ANN001, ANN202
        tokenizer, total = await resolve(owner, model, count)
        return Watched(tokenizer), total

    monkeypatch.setattr(token_counting, "_count_offloaded", watched)
    messages = [
        {"role": "user", "content": "what failed?"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "shell", "input": {}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": _LOG}],
        },
    ]
    body = _forward_anthropic_cut(
        monkeypatch, messages, tools=[{"name": "shell", "input_schema": {"type": "object"}}]
    )

    assert body["messages"][2]["content"][-1]["content"] == _LOG
    assert on_loop == []


def test_anthropic_restore_keeps_client_checkpoints_beside_ccr_instructions(monkeypatch):
    # CCR system instructions add a leading message the client never sent; the
    # breakpoints re-placed after a restore must still align with the client's.
    # Only a new conversation gets the instructions: a recomputed one may be
    # cached, and they would change its system prompt.
    monkeypatch.setattr("headroom.proxy.handlers.anthropic.LOST_PREFIX_BUDGET_SECONDS", -1.0)
    one_hour = {"type": "ephemeral", "ttl": "1h"}
    five_min = {"type": "ephemeral", "ttl": "5m"}
    messages = [
        {"role": "user", "content": "what failed?"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "t1",
                    "name": "shell",
                    "input": {},
                    "cache_control": one_hour,
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "content": _LOG,
                    "cache_control": five_min,
                }
            ],
        },
    ]
    body = _forward_anthropic_cut(
        monkeypatch,
        messages,
        tools=[{"name": "shell", "input_schema": {"type": "object"}}],
        stored=True,
        ccr_inject_system_instructions=True,
    )

    assert "Compressed Context Available" in json.dumps(body["system"])
    call = body["messages"][1]["content"][-1]
    result = body["messages"][2]["content"][-1]
    assert result["content"] == _LOG
    assert call.get("cache_control") == one_hour
    assert result.get("cache_control") == five_min


def test_anthropic_restore_anchors_a_rewritten_tail_beside_ccr_instructions(monkeypatch):
    # Last turn forwarded a 25-block user message; this turn rewrites block 16
    # and the CCR instructions add a leading message last turn's history lacks.
    # The re-placed breakpoint stays on the stable run (block 15), not block 24.
    def blocks(rewritten: bool) -> list[dict]:
        out = [{"type": "tool_result", "tool_use_id": "t1", "content": _LOG}]
        out += [{"type": "text", "text": f"note {i}"} for i in range(1, 25)]
        if rewritten:
            out[16] = {"type": "text", "text": "note 16, edited"}
        return out

    head = [
        {"role": "user", "content": "what failed?"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "shell", "input": {}}],
        },
    ]
    previous = head + [{"role": "user", "content": blocks(rewritten=False)}]
    current = blocks(rewritten=True)
    current[-1] = {**current[-1], "cache_control": {"type": "ephemeral"}}
    body = _forward_anthropic_cut(
        monkeypatch,
        head + [{"role": "user", "content": current}],
        tools=[{"name": "shell", "input_schema": {"type": "object"}}],
        instructions_message=True,
        previous_forwarded=previous,
    )

    restored = body["messages"][-1]["content"]
    assert restored[0]["content"] == _LOG
    marked = [i for i, block in enumerate(restored) if "cache_control" in block]
    assert marked == [15]


def test_anthropic_reanchored_breakpoint_keeps_the_client_checkpoint_it_lands_on(monkeypatch):
    # Same rewritten tail, but the client also checkpoints block 15 for an
    # hour: the final breakpoint re-anchored onto block 15 must not replace it.
    one_hour = {"type": "ephemeral", "ttl": "1h"}

    def blocks(rewritten: bool) -> list[dict]:
        out = [{"type": "tool_result", "tool_use_id": "t1", "content": _LOG}]
        out += [{"type": "text", "text": f"note {i}"} for i in range(1, 25)]
        if rewritten:
            out[16] = {"type": "text", "text": "note 16, edited"}
        return out

    head = [
        {"role": "user", "content": "what failed?"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "shell", "input": {}}],
        },
    ]
    current = blocks(rewritten=True)
    current[15] = {**current[15], "cache_control": one_hour}
    current[-1] = {**current[-1], "cache_control": {"type": "ephemeral"}}
    body = _forward_anthropic_cut(
        monkeypatch,
        head + [{"role": "user", "content": current}],
        tools=[{"name": "shell", "input_schema": {"type": "object"}}],
        instructions_message=True,
        previous_forwarded=head + [{"role": "user", "content": blocks(rewritten=False)}],
    )

    restored = body["messages"][-1]["content"]
    assert restored[15].get("cache_control") == one_hour
