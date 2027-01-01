"""The OpenAI Responses wire shape on ``/v1/compress``.

Codex sends ``input``/``instructions``, not ``messages``. Before this, the
endpoint answered ``400 Missing required field: messages`` and a gateway in
front of Codex failed open on every turn.

The tests that matter here are the ones about what must NOT change. A
Responses transcript carries fields the provider hands back to itself --
``reasoning.encrypted_content`` above all -- and a compressor that rewrites or
reorders them produces a request that is smaller and rejected. Round-trip
fidelity is the feature; the token saving is the easy part.
"""

from __future__ import annotations

import copy
import json
import logging

import pytest

from headroom.proxy.gateway_responses import (
    VIEW_MARKER,
    apply_view,
    build_view,
    carries_view,
    is_responses_body,
    mark_view,
)
from headroom.proxy.gateway_turn import build_provider_body

ENCRYPTED = "gAAAAABqmk3crgbgbbcsDuoytKItfYE_AeLFYB0cl2Ikew"


def codex_body() -> dict:
    """A Responses body with one of each item type Codex actually sends."""
    return {
        "model": "gpt-5-codex",
        "instructions": "You are Codex.",
        "input": [
            {
                "type": "message",
                "id": "msg_1",
                "role": "developer",
                "content": [{"type": "input_text", "text": "project instructions"}],
                "internal_chat_message_metadata_passthrough": {"opaque": True},
            },
            {
                "type": "message",
                "id": "msg_2",
                "role": "user",
                "content": [{"type": "input_text", "text": "list the files"}],
            },
            {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [],
                "encrypted_content": ENCRYPTED,
            },
            {
                "type": "custom_tool_call",
                "id": "ctc_1",
                "call_id": "call_abc",
                "name": "shell",
                "input": "ls -R",
                "status": "completed",
            },
            {
                "type": "custom_tool_call_output",
                "id": "ctco_1",
                "call_id": "call_abc",
                "output": [{"type": "input_text", "text": "a.py\nb.py\n" * 200}],
            },
        ],
    }


def test_a_responses_body_is_recognised_and_a_chat_body_is_not():
    assert is_responses_body(codex_body())
    assert not is_responses_body({"model": "gpt-4o", "messages": []})


def test_a_chat_body_that_happens_to_carry_input_stays_on_the_chat_path():
    """``messages`` is the veto, not a tiebreak.

    Sniffing for ``input`` alone once cost this path a chat body's entire
    ``messages`` list: it was classified as Responses on the way out and the
    transcript was dropped.
    """
    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "input": "stray"}
    assert not is_responses_body(body)
    assert not carries_view(body)

    out = build_provider_body(body, body["messages"], None)
    assert out["messages"] == body["messages"]
    assert out["input"] == "stray"


def test_every_text_slot_becomes_exactly_one_view_message():
    view = build_view(codex_body())
    # instructions + 2 message items + the call's input + the call's output.
    # Only `reasoning` contributes nothing.
    assert len(view.messages) == 5
    assert [m["role"] for m in view.messages] == [
        "system",
        "developer",
        "user",
        "assistant",
        "tool",
    ]
    assert view.messages[-2]["content"] == "ls -R"
    assert view.messages[-1]["tool_call_id"] == "call_abc"


def test_reasoning_is_never_shown_to_the_compressor():
    """What the compressor cannot see, it cannot corrupt.

    Reasoning is the one item that must never reach it: the provider hands
    ``encrypted_content`` back to itself and a single rewritten byte severs the
    model's own chain of thought.
    """
    view = build_view(codex_body())
    blob = "\n".join(str(m["content"]) for m in view.messages)
    assert ENCRYPTED not in blob


def test_an_untouched_view_round_trips_to_an_identical_body():
    body = codex_body()
    view = build_view(body)
    out, changed = apply_view(body, view.messages)
    assert changed is False
    assert out == body


def test_a_rewrite_reaches_the_text_and_nothing_else():
    body = codex_body()
    view = build_view(body)
    rewritten = [dict(m, content="SHORTER") for m in view.messages]
    out, changed = apply_view(body, rewritten)

    assert changed is True
    assert out["instructions"] == "SHORTER"
    assert out["input"][0]["content"][0]["text"] == "SHORTER"
    assert out["input"][4]["output"][0]["text"] == "SHORTER"
    assert out["input"][3]["input"] == "SHORTER"  # the call's own input
    # ...and everything opaque survives byte-for-byte.
    assert out["input"][2] == body["input"][2]
    assert out["input"][2]["encrypted_content"] == ENCRYPTED
    assert out["input"][0]["internal_chat_message_metadata_passthrough"] == {"opaque": True}
    assert [i["type"] for i in out["input"]] == [i["type"] for i in body["input"]]
    assert [i.get("call_id") for i in out["input"]] == [i.get("call_id") for i in body["input"]]


def test_a_view_that_does_not_line_up_is_refused_rather_than_guessed():
    """Fewer messages back than slots means we cannot say which slot lost its
    text. Forwarding the original uncompressed is the only safe answer."""
    body = codex_body()
    view = build_view(body)
    out, changed = apply_view(body, view.messages[:-1])
    assert changed is False
    assert out == body


def test_apply_view_does_not_mutate_the_body_it_was_given():
    body = codex_body()
    before = copy.deepcopy(body)
    view = build_view(body)
    apply_view(body, [dict(m, content="SHORTER") for m in view.messages])
    assert body == before


def test_the_provider_body_goes_back_in_the_shape_the_client_sent():
    body = codex_body()
    body["messages"] = build_view(body).messages
    mark_view(body)

    out = build_provider_body(body, [dict(m, content="SHORTER") for m in body["messages"]], None)

    assert "input" in out and "instructions" in out
    assert "messages" not in out, "the view is ours; the provider must never see it"
    assert VIEW_MARKER not in out, "control keys never reach a provider"
    assert out["input"][0]["content"][0]["text"] == "SHORTER"
    assert out["input"][2]["encrypted_content"] == ENCRYPTED


def test_a_bare_string_input_is_handled():
    body = {"model": "gpt-5-codex", "input": "just a string"}
    view = build_view(body)
    assert [m["content"] for m in view.messages] == ["just a string"]
    out, changed = apply_view(body, [{"role": "user", "content": "shorter"}])
    assert changed is True
    assert out["input"] == "shorter"


def test_string_valued_content_and_output_are_handled():
    """Not every client sends parts; both fields also accept a bare string."""
    body = {
        "model": "gpt-5-codex",
        "input": [
            {"type": "message", "role": "user", "content": "hello"},
            {"type": "function_call_output", "call_id": "c1", "output": "raw output"},
        ],
    }
    view = build_view(body)
    assert [m["content"] for m in view.messages] == ["hello", "raw output"]

    out, changed = apply_view(body, [dict(m, content="X") for m in view.messages])
    assert changed is True
    assert out["input"][0]["content"] == "X"
    assert out["input"][1]["output"] == "X"
    assert out["input"][1]["call_id"] == "c1"


def test_an_empty_input_yields_an_empty_view():
    view = build_view({"model": "gpt-5-codex", "input": []})
    assert view.messages == []
    assert len(view) == 0


def _call_body(item: dict) -> dict:
    return {"model": "gpt-5-codex", "input": [item]}


def test_a_call_input_is_compressible():
    """``custom_tool_call.input`` holds scripts and patches and is resent every
    turn: 8.9% of transcript bytes across real Codex sessions."""
    body = _call_body(
        {"type": "custom_tool_call", "call_id": "c1", "name": "exec", "input": "ls -R " * 500}
    )
    view = build_view(body)
    assert len(view.messages) == 1
    assert view.messages[0]["role"] == "assistant"

    out, changed = apply_view(body, [{"role": "assistant", "content": "ls -R"}])
    assert changed is True
    assert out["input"][0]["input"] == "ls -R"
    assert out["input"][0]["call_id"] == "c1"


def test_json_arguments_are_rewritten_only_when_the_result_still_parses():
    """``function_call.arguments`` is a JSON document the provider parses.

    A compressor works on text and has no reason to emit valid JSON, so
    shortening one would usually turn a working call into a parse error at the
    provider. The field keeps what it had unless the replacement parses.
    """
    body = _call_body(
        {"type": "function_call", "call_id": "c1", "name": "f", "arguments": '{"path": "/tmp/x"}'}
    )
    out, changed = apply_view(body, [{"role": "assistant", "content": "path=/tmp/x"}])
    assert changed is False, "plain text must not replace a JSON document"
    assert out["input"][0]["arguments"] == '{"path": "/tmp/x"}'

    out, changed = apply_view(body, [{"role": "assistant", "content": '{"path":"/tmp/x"}'}])
    assert changed is True, "valid JSON may replace valid JSON"
    assert out["input"][0]["arguments"] == '{"path":"/tmp/x"}'


def test_a_call_input_that_was_never_json_has_nothing_to_protect():
    """The guard is about preserving a parse, not about refusing to compress."""
    body = _call_body(
        {"type": "custom_tool_call", "call_id": "c1", "name": "exec", "input": "pwd && ls"}
    )
    out, changed = apply_view(body, [{"role": "assistant", "content": "pwd"}])
    assert changed is True
    assert out["input"][0]["input"] == "pwd"


# --------------------------------------------------------------------------- #
# CCR re-drive                                                                 #
# --------------------------------------------------------------------------- #


def test_the_ccr_tool_is_declared_in_the_flat_responses_shape():
    """Responses rejects the chat-completions nested declaration.

    Falling through to the OpenAI shape would inject a tool the provider
    refuses, on exactly the turns where compression markers made it necessary.
    """
    from headroom.ccr import CCR_TOOL_NAME
    from headroom.ccr.tool_injection import create_ccr_tool_definition

    flat = create_ccr_tool_definition("openai_responses")
    assert flat["type"] == "function"
    assert flat["name"] == CCR_TOOL_NAME
    assert "function" not in flat, "that is the chat-completions shape"
    assert "hash" in flat["parameters"]["properties"]

    nested = create_ccr_tool_definition("openai")
    assert nested["function"]["name"] == CCR_TOOL_NAME, "chat shape must not change"


def test_arming_ccr_on_a_responses_turn_injects_the_flat_tool():
    from headroom.ccr import CCR_TOOL_NAME
    from headroom.proxy.gateway_turn import (
        GatewayCapabilities,
        RequestTransformResult,
        arm_ccr_redrive,
    )

    caps = GatewayCapabilities(can_redrive=True, can_relay_response=True, session_affinity=True)
    result = RequestTransformResult(
        messages=[], tools=[], ctx=None, transforms=[], redrive_armed=False
    )
    armed = arm_ccr_redrive(
        result,
        provider="openai",
        caps=caps,
        mode="ccr",
        ccr_hashes=["abc123"],
        responses_shape=True,
    )
    assert armed is True
    injected = [t for t in result.tools if t.get("name") == CCR_TOOL_NAME]
    assert len(injected) == 1
    assert "function" not in injected[0], "a Responses turn needs the flat shape"


def test_a_redrive_goes_back_in_the_responses_shape():
    """The second request must look like the first.

    ``_redrive_payload`` wrote ``messages`` unconditionally, so a re-drive on a
    Responses turn handed the gateway a body carrying both ``input`` and
    ``messages`` -- which the provider rejects. This covers every re-drive, CCR
    and tool-router alike.
    """
    from headroom.proxy.gateway_turn import PendingTurn, Step, _redrive_payload

    body = codex_body()
    view = build_view(body)
    turn = PendingTurn(
        turn_id="t1",
        session_key=None,
        session_id=None,
        provider="openai",
        model="gpt-5-codex",
        body=body,
        ctx=None,
        obligations=["redrive"],
        outcome_draft=None,
        created_at=0.0,
        deadline=0.0,
        wire_shape="openai_responses",
    )
    step = Step(
        kind="redrive",
        messages=[dict(m, content="SHORTER") for m in view.messages],
        tools=None,
    )

    sent = _redrive_payload(turn, step)["request"]

    assert "input" in sent
    assert "messages" not in sent, "the provider rejects a body carrying both"
    assert sent["input"][0]["content"][0]["text"] == "SHORTER"
    assert sent["input"][2]["encrypted_content"] == ENCRYPTED


def test_a_responses_body_with_no_view_never_grows_a_messages_key():
    """The bypass header returns before a view is built.

    ``build_provider_body`` used to add ``messages`` unconditionally, so
    ``x-headroom-bypass: true`` -- the path whose whole job is to change
    nothing -- turned every Codex request into a provider 400: "Unsupported
    parameter: 'messages'. In the Responses API, this parameter has moved to
    'input'."
    """
    body = codex_body()
    assert not carries_view(body)

    out = build_provider_body(body, [], None)

    assert "messages" not in out
    assert out["input"] == body["input"]
    assert out["instructions"] == body["instructions"]


def test_a_view_that_cannot_map_back_forwards_the_original_transcript():
    """Fail open on the transcript, not on a half-applied rewrite."""
    body = codex_body()
    body["messages"] = build_view(body).messages
    mark_view(body)

    # One message short: the slots cannot be matched up.
    out = build_provider_body(body, body["messages"][:-1], None)

    assert "messages" not in out
    assert out["input"] == codex_body()["input"], "the original goes out untouched"


class _ShortenToolDescriptions:
    """A turn hook that trims every tool description (tool-search's trim tier)."""

    name = savings_source = "tool_search"
    stream_safe = True

    def __init__(self) -> None:
        self.seen: list = []

    def on_request(self, ctx) -> None:
        self.seen = list(ctx.tools or [])
        ctx.tools = [dict(t, description="short") for t in ctx.tools or []]


def test_codex_additional_tools_reach_the_tool_hooks_and_go_back_as_carriers(
    make_headroom_client,
):
    """Codex >= 0.149 sends its tools as an ``additional_tools`` input item, not
    top-level ``tools``. The gateway turn never lifted them, so tool hooks and
    compaction saw no Codex tool (the LiteLLM POC: 1% saved on Codex vs 24% on
    Claude Code). The provider must still get the carrier, never top-level tools.
    """
    from headroom.proxy.turn_hooks import register_turn_hook

    hook = _ShortenToolDescriptions()
    register_turn_hook(hook)
    body = codex_body()
    tool = {"type": "function", "name": "wait", "description": "Waits. " * 200, "parameters": {}}
    body["input"].insert(
        0, {"type": "additional_tools", "id": "at_1", "role": "developer", "tools": [tool]}
    )
    body["gateway"] = {"can_redrive": False, "can_relay_response": False}

    resp = make_headroom_client(optimize=False).post("/v1/compress", json=body)

    assert resp.status_code == 200, resp.text
    sent = resp.json()["body"]
    assert [t["name"] for t in hook.seen] == ["wait"]
    assert "tools" not in sent, "Codex declared its tools in input; keep them there"
    carrier = sent["input"][0]
    assert carrier["type"] == "additional_tools" and carrier["id"] == "at_1"
    assert carrier["tools"][0]["description"] == "short"
    assert [i["type"] for i in sent["input"]] == [i["type"] for i in body["input"]]
    assert not any(k.startswith("_headroom") for k in sent)


def test_a_responses_redrive_keeps_reloaded_tools_in_the_carrier():
    from headroom.proxy.gateway_turn import PendingTurn, Step, _redrive_payload

    body = codex_body()
    body["input"].insert(0, {"type": "additional_tools", "id": "at_1", "tools": [{"name": "a"}]})
    turn = PendingTurn(
        turn_id="t1",
        session_key=None,
        session_id=None,
        provider="openai",
        model="gpt-5-codex",
        body=body,
        ctx=None,
        obligations=["redrive"],
        outcome_draft=None,
        created_at=0.0,
        deadline=0.0,
        wire_shape="openai_responses",
    )
    step = Step(kind="redrive", messages=None, tools=[{"name": "a"}, {"name": "headroom_retrieve"}])

    sent = _redrive_payload(turn, step)["request"]

    assert "tools" not in sent
    assert [t["name"] for t in sent["input"][0]["tools"]] == ["a", "headroom_retrieve"]


_SEARCH_CALL = {
    "type": "function_call",
    "id": "fc_9",
    "call_id": "call_search",
    "name": "tool_search",
    "arguments": '{"query": "wait"}',
}
_REASONING = {"type": "reasoning", "id": "rs_9", "summary": [], "encrypted_content": ENCRYPTED}
_RESULT = "Loaded tools: wait."


@pytest.mark.parametrize("shape", ["native", "chat"])
def test_a_codex_redrive_carries_the_tool_exchange_a_hook_appended(shape: str):
    """A re-drive hook reloads tools and appends the model's search call and its
    result. The provider must get both, in Responses shape after the original
    transcript (with the hook's edits), plus the reloaded carrier -- not the
    original input alone."""
    from headroom.proxy.gateway_turn import PendingTurn, Step, _redrive_payload

    body = codex_body()
    body["input"].insert(0, {"type": "additional_tools", "id": "at_1", "tools": [{"name": "a"}]})
    original_len = len(body["input"])
    view = build_view(body).messages
    if shape == "native":  # what the CCR continuation appends
        appended = [
            _REASONING,
            _SEARCH_CALL,
            {"type": "function_call_output", "call_id": "call_search", "output": _RESULT},
        ]
    else:  # what a chat-shaped re-drive hook appends
        appended = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_search",
                        "type": "function",
                        "function": {"name": "tool_search", "arguments": '{"query": "wait"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_search", "content": _RESULT},
        ]
    turn = PendingTurn(
        turn_id="t1",
        session_key=None,
        session_id=None,
        provider="openai",
        model="gpt-5-codex",
        body=body,
        ctx=None,
        obligations=["redrive"],
        outcome_draft=None,
        created_at=0.0,
        deadline=0.0,
        wire_shape="openai_responses",
        view_len=len(view),
    )
    edited = [dict(view[1], content="EDITED"), *view[2:]]
    step = Step(
        kind="redrive",
        messages=[view[0], *edited, *appended],
        tools=[{"name": "a"}, {"name": "wait"}],
    )

    sent = _redrive_payload(turn, step)["request"]

    assert "messages" not in sent and "tools" not in sent
    assert [t["name"] for t in sent["input"][0]["tools"]] == ["a", "wait"]
    assert sent["input"][1]["content"][0]["text"] == "EDITED"
    tail = sent["input"][original_len:]
    calls = [i for i in tail if i.get("type") == "function_call"]
    outputs = [i for i in tail if i.get("type") == "function_call_output"]
    assert [(c["call_id"], c["name"], c["arguments"]) for c in calls] == [
        ("call_search", "tool_search", '{"query": "wait"}')
    ]
    assert [(o["call_id"], o["output"]) for o in outputs] == [("call_search", _RESULT)]
    assert tail.index(calls[0]) < tail.index(outputs[0])
    if shape == "native":
        assert tail == appended, "provider items go back exactly as the provider sent them"
    assert body["input"][1]["content"][0]["text"] == "project instructions", "turn body untouched"


def test_a_shaped_redrive_maps_the_prefix_and_keeps_the_appended_exchange():
    """Shaping added an instructions slot the hook's view lacks; with an appended
    exchange the view is longer than either layout, so the prefix must still be
    mapped against the pre-shaping layout."""
    from headroom.proxy.gateway_turn import PendingTurn, Step, _redrive_payload

    body = codex_body()
    del body["instructions"]
    view = build_view(body).messages
    shaped = dict(body, instructions="STEER")
    turn = PendingTurn(
        turn_id="t1",
        session_key=None,
        session_id=None,
        provider="openai",
        model="gpt-5-codex",
        body=shaped,
        ctx=None,
        obligations=["redrive"],
        outcome_draft=None,
        created_at=0.0,
        deadline=0.0,
        wire_shape="openai_responses",
        steering_block="STEER",
        view_len=len(view),
    )
    output = {"type": "function_call_output", "call_id": "call_search", "output": _RESULT}
    step = Step(
        kind="redrive",
        messages=[dict(view[0], content="EDITED"), *view[1:], _SEARCH_CALL, output],
        tools=None,
    )

    sent = _redrive_payload(turn, step)["request"]

    assert sent["instructions"] == "STEER"
    assert sent["input"][0]["content"][0]["text"] == "EDITED"
    assert sent["input"][-2:] == [_SEARCH_CALL, output]


def test_a_redrive_with_the_lift_off_adds_hook_tools_to_the_carrier(monkeypatch):
    from headroom.proxy.gateway_responses import set_responses_tools

    monkeypatch.setenv("HEADROOM_CODEX_ADDITIONAL_TOOLS_LIFT", "0")
    body = codex_body()
    body["input"].insert(0, {"type": "additional_tools", "id": "at_1", "tools": [{"name": "a"}]})

    set_responses_tools(body, [{"name": "headroom_retrieve"}])

    assert "tools" not in body
    assert [t["name"] for t in body["input"][0]["tools"]] == ["a", "headroom_retrieve"]


def test_a_codex_reread_gets_no_dedup_pointer_into_view_messages(make_headroom_client, monkeypatch):
    """`[↑NL same as msg M]` numbers Headroom's view messages. In the LiteLLM
    POC the second read of a file became `same as msg 10` while input item 10
    was an empty reasoning item (the read was item 9) and nothing numbers
    Responses items, so the model could not follow it to the file."""
    monkeypatch.setenv("HEADROOM_DEDUPE", "1")
    client = make_headroom_client()
    source = "\n".join(f"def handler_{i}(value):\n    return value * {i}" for i in range(200))
    items: list[dict] = [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Fix it."}]}
    ]
    for n in (1, 2):
        items.append(
            {"type": "reasoning", "id": f"rs_{n}", "summary": [], "encrypted_content": ENCRYPTED}
        )
        items.append(
            {
                "type": "custom_tool_call",
                "call_id": f"call_{n}",
                "name": "exec",
                "input": 'const r = await tools.exec_command({cmd:"cat app.py"});',
            }
        )
        items.append(
            {
                "type": "custom_tool_call_output",
                "call_id": f"call_{n}",
                "output": [{"type": "input_text", "text": source}],
            }
        )
    body = {
        "model": "gpt-5-codex",
        "input": items,
        "gateway": {"can_redrive": False, "can_relay_response": False},
    }

    resp = client.post("/v1/compress", json=body)

    assert resp.status_code == 200, resp.text
    assert "same as msg" not in json.dumps(resp.json()["body"])


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def test_a_plain_string_input_goes_through_without_a_map_back_warning(make_headroom_client):
    """Every short Responses request (`input` a plain string, or a turn with
    nothing to shorten) logged "view did not map back": `apply_view` reports
    "nothing changed" and "misaligned" the same way."""
    client = make_headroom_client()
    records = _Records()
    gateway_log = logging.getLogger("headroom.proxy.gateway_turn")
    gateway_log.addHandler(records)  # after startup: the proxy reconfigures logging
    try:
        resp = client.post(
            "/v1/compress",
            json={
                "model": "gpt-5-codex",
                "input": "Reply with the single word OK.",
                "gateway": {"can_redrive": False, "can_relay_response": False},
            },
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["body"]["input"] == "Reply with the single word OK."
        assert resp.json()["wire_shape"] == "openai_responses"
        assert not [m for m in records.messages if "map back" in m]

        # A view that really does not line up still says so.
        body = codex_body()
        body["messages"] = build_view(body).messages
        mark_view(body)
        build_provider_body(body, body["messages"][:-1], None)
        assert [m for m in records.messages if "map back" in m]
    finally:
        gateway_log.removeHandler(records)


class _CondenseFromTurnTwo:
    """A hook whose answer changes between turns, as skill-search's listing
    condense did on a cold model: turn 1 leaves the developer message as
    written, later turns shorten it."""

    name = savings_source = "skill_search"
    stream_safe = True
    prefix_stable = False

    def __init__(self) -> None:
        self.turns = 0

    def on_request(self, ctx) -> None:
        self.turns += 1
        if self.turns == 1:
            return
        out = []
        for item in ctx.messages:
            if item.get("role") in ("developer", "system") and "skills" in json.dumps(item):
                item = {**item, "content": "skills: short"}
            out.append(item)
        ctx.messages = out


class _CondenseInPlaceFromTurnTwo(_CondenseFromTurnTwo):
    """The same rewrite, replacing the slot in the list it was handed."""

    def on_request(self, ctx) -> None:
        self.turns += 1
        if self.turns == 1:
            return
        for i, item in enumerate(ctx.messages):
            if item.get("role") in ("developer", "system") and "skills" in json.dumps(item):
                ctx.messages[i] = {**item, "content": "skills: short"}


@pytest.mark.parametrize("prefix_mode", ["track", "replay"])
@pytest.mark.parametrize("hook", [_CondenseFromTurnTwo, _CondenseInPlaceFromTurnTwo])
def test_a_hook_cannot_rewrite_what_a_codex_session_already_sent(
    make_headroom_client, monkeypatch, hook, prefix_mode
):
    """Codex via LiteLLM: on turn 2 a hook rewrote turn 1's developer message
    (the skill listing), so OpenAI's prompt cache missed from item 1 on in 16
    of 20 bench trials. On a session turn, every item the caller already sent
    must go out byte-identical, and prompt_cache_key is kept. Replay mode has
    no stored copy of turn 1, so it keeps every item before the last model
    item as the pipeline rendered it."""
    from headroom.proxy.turn_hooks import register_turn_hook

    monkeypatch.setenv("HEADROOM_PREFIX_MODE", prefix_mode)

    register_turn_hook(hook())
    client = make_headroom_client(optimize=False)
    listing = {
        "type": "message",
        "role": "developer",
        "content": [{"type": "input_text", "text": "<skills_instructions> " + "skills " * 80}],
    }
    turn1 = codex_body()
    turn1["input"].insert(1, listing)
    turn1["prompt_cache_key"] = "thread-1"
    turn1["config"] = {"session_id": "thread-1"}
    turn1["gateway"] = {"can_redrive": False, "can_relay_response": False}

    first = client.post("/v1/compress", json=turn1)
    assert first.status_code == 200, first.text
    sent1 = first.json()["body"]

    turn2 = copy.deepcopy(turn1)
    turn2["input"].append(
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "next"}]}
    )
    second = client.post("/v1/compress", json=turn2)
    assert second.status_code == 200, second.text
    sent2 = second.json()["body"]

    assert sent2["prompt_cache_key"] == "thread-1"
    assert sent2["input"][: len(sent1["input"])] == sent1["input"]


def _two_codex_turns(client, *items):
    """Turn 1 (no model item yet, so all of it is the live tail), then turn 1
    plus a model reply and a new user message. Returns both returned inputs."""
    turn1 = {
        "model": "gpt-5-codex",
        "instructions": "You are Codex.",
        "input": list(items),
        "prompt_cache_key": "thread-2",
        "config": {"session_id": "thread-2"},
        "gateway": {"can_redrive": False, "can_relay_response": False},
    }
    first = client.post("/v1/compress", json=turn1)
    assert first.status_code == 200, first.text
    turn2 = copy.deepcopy(turn1)
    turn2["input"] += [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "ok"}],
        },
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "next"}]},
    ]
    second = client.post("/v1/compress", json=turn2)
    assert second.status_code == 200, second.text
    return first.json()["body"]["input"], second.json()["body"]["input"]


def _text_item(role: str, text: str) -> dict:
    kind = "output_text" if role == "assistant" else "input_text"
    return {"type": "message", "role": role, "content": [{"type": kind, "text": text}]}


class _ShortenListing:
    """Shortens the skill listing on every turn: a pure function of the message."""

    name = savings_source = "skill_search"
    stream_safe = True

    def on_request(self, ctx) -> None:
        ctx.messages = [
            {**m, "content": "skills: short"}
            if m.get("role") == "developer" and "skills" in json.dumps(m)
            else m
            for m in ctx.messages
        ]


@pytest.mark.parametrize("prefix_mode", ["track", "replay"])
def test_a_consistent_hook_rewrite_is_returned_on_both_turns(
    make_headroom_client, monkeypatch, prefix_mode
):
    """A hook that shortens the developer listing on every turn: replay mode
    returned it shortened on turn 1 and as written on turn 2, once the listing
    was before the last model message, busting the cache tracked mode kept."""
    from headroom.proxy.turn_hooks import register_turn_hook

    monkeypatch.setenv("HEADROOM_PREFIX_MODE", prefix_mode)
    register_turn_hook(_ShortenListing())
    client = make_headroom_client(optimize=False)
    sent1, sent2 = _two_codex_turns(
        client, _text_item("developer", "<skills> " + "skills " * 80), _text_item("user", "go")
    )
    assert "skills: short" in json.dumps(sent1[0])
    assert sent2[: len(sent1)] == sent1


class _MarkRepeats:
    """A user message that repeats an earlier one becomes ``(repeat)``: its
    output depends on messages 0..i only, so it is prefix-stable."""

    name = savings_source = "repeat_marker"
    stream_safe = True

    @staticmethod
    def rewrite(messages: list) -> list:
        seen: set[str] = set()
        out = []
        for m in messages:
            key = json.dumps(m.get("content"), sort_keys=True)
            if m.get("role") == "user" and key in seen:
                m = {**m, "content": "(repeat)"}
            seen.add(key)
            out.append(m)
        return out

    def on_request(self, ctx) -> None:
        ctx.messages = self.rewrite(ctx.messages)

    def on_pipeline_event(self, event):
        from headroom.pipeline import PipelineStage

        if event.stage is not PipelineStage.PRE_SEND:
            return None
        event.messages = self.rewrite(event.messages)
        return event


@pytest.mark.parametrize("prefix_mode", ["track", "replay"])
@pytest.mark.parametrize("stage", ["turn_hook", "send_stage"])
def test_a_prefix_stable_rewrite_keeps_the_returned_prefix(
    make_headroom_client, monkeypatch, prefix_mode, stage
):
    """A rewrite whose output for message i depends on messages 0..i: running
    it again over the whole history on turn 2 must return turn 1's bytes."""
    monkeypatch.setenv("HEADROOM_PREFIX_MODE", prefix_mode)
    marker = _MarkRepeats()
    if stage == "turn_hook":
        from headroom.proxy.turn_hooks import register_turn_hook

        register_turn_hook(marker)
        client = make_headroom_client(optimize=False)
    else:
        client = make_headroom_client(
            optimize=False, pipeline_extensions=[marker], discover_pipeline_extensions=False
        )
    sent1, sent2 = _two_codex_turns(
        client,
        _text_item("user", "run the tests"),
        _text_item("assistant", "done"),
        _text_item("user", "run the tests"),
    )
    assert "(repeat)" in json.dumps(sent1[2])
    assert sent2[: len(sent1)] == sent1


class _ShortenListingFromTurnTwo(_ShortenListing):
    """Declares that its rewrites are not prefix-stable (they change by turn)."""

    prefix_stable = False

    def __init__(self) -> None:
        self.calls = 0

    def on_request(self, ctx) -> None:
        self.calls += 1
        if self.calls > 1:
            super().on_request(ctx)


@pytest.mark.parametrize("prefix_mode", ["track", "replay"])
def test_a_declared_prefix_unstable_hook_is_skipped_in_replay_mode(
    make_headroom_client, monkeypatch, prefix_mode
):
    from headroom.proxy.turn_hooks import register_turn_hook

    monkeypatch.setenv("HEADROOM_PREFIX_MODE", prefix_mode)
    hook = _ShortenListingFromTurnTwo()
    register_turn_hook(hook)
    client = make_headroom_client(optimize=False)
    sent1, sent2 = _two_codex_turns(
        client, _text_item("developer", "<skills> " + "skills " * 80), _text_item("user", "go")
    )
    assert hook.calls == (0 if prefix_mode == "replay" else 2)
    assert sent2[: len(sent1)] == sent1


class _EditListingInPlaceFromTurnTwo:
    """From turn 2, edits the developer listing's dict in place instead of
    replacing its list slot."""

    name = savings_source = "skill_search"
    stream_safe = True

    def __init__(self) -> None:
        self.calls = 0

    def on_request(self, ctx) -> None:
        self.calls += 1
        if self.calls < 2:
            return
        for m in ctx.messages:
            if m.get("role") == "developer" and "skills" in json.dumps(m):
                m["content"] = "skills: short"


def test_an_in_place_hook_edit_of_a_sent_message_is_put_back(make_headroom_client):
    from headroom.proxy.turn_hooks import register_turn_hook

    register_turn_hook(_EditListingInPlaceFromTurnTwo())
    client = make_headroom_client(optimize=False)
    sent1, sent2 = _two_codex_turns(
        client, _text_item("developer", "<skills> " + "skills " * 80), _text_item("user", "go")
    )
    assert "skills: short" not in json.dumps(sent1)
    assert sent2[: len(sent1)] == sent1


class _TagListing:
    name = savings_source = "skill_search"
    stream_safe = True

    def on_request(self, ctx) -> None:
        ctx.tags["skill_listing"] = "as_written_pinned"


def test_stats_count_conversations_pinned_as_written(make_headroom_client):
    """A conversation whose first request missed the condense wait keeps its
    text as written; /stats/savings must show how many did."""
    from headroom.proxy.condense_outcomes import get_condense_outcomes
    from headroom.proxy.turn_hooks import register_turn_hook

    get_condense_outcomes().reset()
    register_turn_hook(_TagListing())
    client = make_headroom_client(optimize=False)
    body = codex_body()
    body["config"] = {"session_id": "thread-9"}
    body["gateway"] = {"can_redrive": False, "can_relay_response": False}
    for _ in range(2):
        assert client.post("/v1/compress", json=body).status_code == 200

    counts = client.get("/stats/savings").json()["condense_since_start"]["skill_listing"]
    assert counts == {
        "requests": {"as_written_pinned": 2},
        "conversations": {"as_written_pinned": 1},
    }
