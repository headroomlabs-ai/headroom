"""Gemini ``generateContent`` and Bedrock Converse bodies on ``/v1/compress``.

What matters is what must NOT change: every part the provider needs back
(``thoughtSignature``, ``functionCall``, ``toolUse``, ``cachePoint``) comes back
byte-identical, and the body comes back in the shape it arrived in.
"""

from __future__ import annotations

import copy
import json
from unittest.mock import AsyncMock

import pytest

from headroom.proxy.gateway_native import apply_view, attach_view, native_shape
from headroom.transforms.code_compressor import _check_tree_sitter_available
from tests.gateway.samples import anthropic_tool_history

GREP = "\n".join(
    f"headroom/proxy/handlers/openai.py:{i}:    value_{i} = compute(value_{i})"
    for i in range(1, 400)
)
SIGNATURE = "CtYBAdHtim9vDGb1wQ5opaque"


def _compress(client, body, gateway=None, **config):
    sent = {
        **copy.deepcopy(body),
        "gateway": gateway or {},
        "config": {"mode": "lossless", **config},
    }
    resp = client.post("/v1/compress", json=sent)
    assert resp.status_code == 200, resp.text
    return resp.json()


def gemini_body() -> dict:
    return {
        "model": "gemini-2.5-pro",
        "systemInstruction": {"parts": [{"text": "You are a coding agent."}]},
        "contents": [
            {"role": "user", "parts": [{"text": "Find the values."}]},
            {
                "role": "model",
                "parts": [
                    {
                        "functionCall": {"name": "grep", "args": {"pattern": "value_"}},
                        "thoughtSignature": SIGNATURE,
                    }
                ],
            },
            {
                "role": "user",
                "parts": [{"functionResponse": {"name": "grep", "response": {"output": GREP}}}],
            },
        ],
        "tools": [{"functionDeclarations": [{"name": "grep", "parameters": {"type": "object"}}]}],
        "generationConfig": {"temperature": 0},
    }


def converse_body() -> dict:
    rows = [{"id": i, "name": f"item {i}", "status": "active"} for i in range(50)]
    return {
        "model": "bedrock/anthropic.claude-sonnet-4-5",
        "system": [{"text": "You are a coding agent."}, {"cachePoint": {"type": "default"}}],
        "messages": [
            {"role": "user", "content": [{"text": "Find the values."}]},
            {
                "role": "assistant",
                "content": [
                    {"toolUse": {"toolUseId": "tu_1", "name": "grep", "input": {"p": "value_"}}}
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "toolResult": {
                            "toolUseId": "tu_1",
                            "content": [{"text": GREP}, {"json": {"rows": rows}}],
                            "status": "success",
                        }
                    },
                    {"cachePoint": {"type": "default"}},
                ],
            },
        ],
        "inferenceConfig": {"maxTokens": 1024},
        "toolConfig": {"tools": [{"toolSpec": {"name": "grep", "inputSchema": {"json": {}}}}]},
    }


def test_a_gemini_body_comes_back_as_gemini_with_its_tool_output_folded(headroom_client):
    sent = gemini_body()
    data = _compress(headroom_client, sent)
    body = data["body"]

    assert data["wire_shape"] == "gemini"
    assert "messages" not in body
    assert {k: v for k, v in body.items() if k != "contents"} == {
        k: v for k, v in sent.items() if k != "contents"
    }
    assert body["contents"][:2] == sent["contents"][:2]
    folded = body["contents"][2]["parts"][0]["functionResponse"]["response"]["output"]
    assert len(folded) < len(GREP)
    assert all(f"value_{i} = compute(value_{i})" in folded for i in range(1, 400))


def test_a_converse_body_comes_back_as_converse_with_its_tool_output_folded(headroom_client):
    sent = converse_body()
    data = _compress(headroom_client, sent)
    body = data["body"]

    assert data["wire_shape"] == "converse"
    assert {k: v for k, v in body.items() if k != "messages"} == {
        k: v for k, v in sent.items() if k != "messages"
    }
    assert body["messages"][:2] == sent["messages"][:2]
    result_block, cache_point = body["messages"][2]["content"]
    assert cache_point == {"cachePoint": {"type": "default"}}
    result = result_block["toolResult"]
    assert result["toolUseId"] == "tu_1" and result["status"] == "success"
    folded, rows = result["content"]
    assert len(folded["text"]) < len(GREP)
    assert all(f"value_{i} = compute(value_{i})" in folded["text"] for i in range(1, 400))
    assert isinstance(rows["json"], dict)
    json.dumps(rows["json"])
    assert data["obligations"] == []


@pytest.mark.parametrize(
    "messages",
    [
        anthropic_tool_history(),
        [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        # Untyped parts, but `system` is not a Converse role.
        [
            {"role": "system", "content": [{"text": "You are terse."}]},
            {"role": "user", "content": [{"text": "hi"}]},
        ],
    ],
    ids=["anthropic", "openai-typed", "openai-untyped-system"],
)
def test_a_messages_body_is_not_mistaken_for_converse(headroom_client, messages):
    sent = {"model": "claude-sonnet-4-5", "messages": messages}
    assert native_shape(sent) is None
    data = _compress(headroom_client, sent)

    assert data["wire_shape"] == "messages"
    assert [m["role"] for m in data["body"]["messages"]] == [m["role"] for m in messages]
    assert data["messages"] == data["body"]["messages"]


def test_a_client_supplied_view_marker_is_ignored(headroom_client):
    sent = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        "_headroom_native_view": {"shape": "gemini"},
    }
    data = _compress(headroom_client, sent)

    assert data["body"]["messages"] == sent["messages"]


def test_without_a_gateway_block_native_bodies_are_handled_as_before(headroom_client):
    converse = converse_body()
    resp = headroom_client.post("/v1/compress", json=converse)
    assert resp.status_code == 200, resp.text
    returned = resp.json()["messages"]
    assert [m["role"] for m in returned] == ["user", "assistant", "user"]
    assert returned[1] == converse["messages"][1]

    resp = headroom_client.post("/v1/compress", json=gemini_body())
    assert resp.status_code == 400


def test_counts_the_caller_sends_are_in_native_messages(headroom_client):
    sent = converse_body()
    sent["system"] = [{"text": f"Rule {i}."} for i in range(3)]
    data = _compress(headroom_client, sent, session_id="native-frozen", frozen_message_count=3)

    assert data["body"]["messages"] == sent["messages"]
    assert data["session"]["frozen_message_count"] == 3


REDRIVE_GATEWAY = {"can_redrive": True, "session_affinity": True, "can_relay_response": True}

# Log output the CCR pipeline replaces with a retrieval marker (see
# `test_ccr_still_works_on_a_chat_gateway_turn`), so a mode that lets markers
# through would show one here.
LOGS = "\n".join(
    f"2026-01-01T00:00:{i % 60:02d} INFO worker-{i % 5} processed batch {i} in {i % 13}ms"
    for i in range(3000)
)


def gemini_logs_body() -> dict:
    body = gemini_body()
    body["contents"][2]["parts"][0]["functionResponse"]["response"]["output"] = LOGS
    return body


def converse_logs_body() -> dict:
    body = converse_body()
    body["messages"][2]["content"][0]["toolResult"]["content"] = [{"text": LOGS}]
    return body


def _carries_ccr_marker(data: dict) -> bool:
    blob = json.dumps(data["body"])
    return bool(data["ccr_hashes"]) or "hash=" in blob or "<<ccr:" in blob


def test_native_turns_are_never_asked_to_redrive(headroom_client):
    data = _compress(headroom_client, converse_body(), gateway=REDRIVE_GATEWAY, mode=None)

    assert "redrive" not in data["obligations"]
    assert "relay_usage" in data["obligations"]


@pytest.mark.parametrize(
    ("make_body", "shape"),
    [(gemini_logs_body, "gemini"), (converse_logs_body, "converse")],
    ids=["gemini", "converse"],
)
def test_ccr_mode_is_rejected_for_native_bodies(headroom_client, make_body, shape):
    sent = {**make_body(), "gateway": REDRIVE_GATEWAY, "config": {"mode": "ccr"}}

    resp = headroom_client.post("/v1/compress", json=sent)

    assert resp.status_code == 400, resp.text
    error = resp.json()["error"]
    assert error["type"] == "invalid_request"
    assert f"config.mode='ccr' is not supported for {shape} bodies" in error["message"]
    for supported in ("lossless", "lossy_inline", "lossless_then_lossy"):
        assert supported in error["message"]


@pytest.mark.parametrize("mode", [None, "lossless", "lossy_inline", "lossless_then_lossy"])
@pytest.mark.parametrize(
    ("make_body", "native"),
    [(gemini_logs_body, "contents"), (converse_logs_body, "messages")],
    ids=["gemini", "converse"],
)
def test_other_modes_forward_native_bodies_without_ccr_markers(
    headroom_client, make_body, native, mode
):
    sent = make_body()
    data = _compress(headroom_client, sent, gateway=REDRIVE_GATEWAY, mode=mode)
    body = data["body"]

    assert not _carries_ccr_marker(data)
    assert data["wire_shape"] == ("gemini" if native == "contents" else "converse")
    assert {k: v for k, v in body.items() if k != native} == {
        k: v for k, v in sent.items() if k != native
    }
    assert body[native][:2] == sent[native][:2]
    assert len(body[native]) == len(sent[native])


def test_ccr_still_works_on_a_chat_gateway_turn(headroom_client):
    sent = {
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": "Run it."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": LOGS},
            {"role": "user", "content": "Summarize."},
        ],
    }
    data = _compress(headroom_client, sent, gateway=REDRIVE_GATEWAY, mode="ccr")

    assert data["wire_shape"] == "messages"
    assert _carries_ccr_marker(data)


def test_native_bodies_get_no_dedup_pointer_into_view_messages(make_headroom_client, monkeypatch):
    # `[↑NL same as msg M]` counts Headroom's view messages, which are not the
    # caller's native messages.
    monkeypatch.setenv("HEADROOM_DEDUPE", "1")
    client = make_headroom_client()
    output = "\n".join(f"2026-01-01 worker-{i} finished job {i}" for i in range(400))
    messages = [{"role": "user", "content": [{"text": "Run it twice."}]}]
    for n in (1, 2):
        use = {"toolUseId": f"tu_{n}", "name": "Bash", "input": {}}
        result = {"toolUseId": f"tu_{n}", "content": [{"text": output}], "status": "success"}
        messages.append({"role": "assistant", "content": [{"toolUse": use}]})
        messages.append({"role": "user", "content": [{"toolResult": result}]})
    sent = {**converse_body(), "messages": messages}

    data = _compress(client, sent, mode=None)

    assert "same as msg" not in json.dumps(data["body"])


def test_a_converse_fail_open_answer_keeps_its_own_messages(headroom_client, monkeypatch):
    proxy = headroom_client.app.state.proxy
    monkeypatch.setattr(proxy, "_run_compression_in_executor", AsyncMock(side_effect=TimeoutError))
    sent = converse_body()
    data = _compress(headroom_client, sent)

    assert data["body"]["messages"] == sent["messages"]
    assert data["messages"] == sent["messages"]


def _view_of(body):
    body = {**copy.deepcopy(body), "gateway": {}}
    assert attach_view(body)
    marker = body.pop("_headroom_native_view")
    view = body.pop("messages")
    body.pop("gateway")
    return body, marker, view


@pytest.mark.parametrize("rewritten", ["not json", "[1, 2]"])
def test_a_json_slot_is_only_written_back_as_the_same_json_type(rewritten):
    body, marker, view = _view_of(converse_body())
    json_slot = next(
        i for i, m in enumerate(view) if m["role"] == "tool" and m["content"].startswith("{")
    )
    view[json_slot] = {**view[json_slot], "content": rewritten}

    out, aligned = apply_view(body, marker, view)

    assert aligned
    assert out["messages"] == converse_body()["messages"]


def test_a_view_that_does_not_line_up_forwards_the_original():
    body, marker, view = _view_of(converse_body())

    out, aligned = apply_view(body, marker, [*view, {"role": "user", "content": "extra"}])

    assert not aligned
    assert out["messages"] == converse_body()["messages"]


def _gemini_read(response_id=None):
    body = gemini_body()
    body["contents"][1]["parts"][0]["functionCall"]["name"] = "Read"
    response = body["contents"][2]["parts"][0]["functionResponse"]
    response["name"] = "Read"
    if response_id:
        response["id"] = response_id
    return body


def _converse_read():
    body = converse_body()
    body["messages"][1]["content"][0]["toolUse"]["name"] = "Read"
    return body


@pytest.mark.parametrize(
    "sent",
    [_gemini_read(), _gemini_read(response_id="resp_1"), _converse_read()],
    ids=["gemini", "gemini-response-id-only", "converse"],
)
def test_a_read_result_keeps_its_bytes_because_the_tool_name_is_seen(headroom_client, sent):
    data = _compress(headroom_client, sent)

    native = "contents" if "contents" in sent else "messages"
    assert data["body"][native] == sent[native]


def test_a_later_review_does_not_reach_a_paste_before_a_model_turn_with_no_view_content(
    make_headroom_client,
):
    """An image-only reply is not in the view, yet it ended the turn before it."""
    client = make_headroom_client(disable_kompress=True)
    paste = "def step(x):\n    return x * 2\n" * 100
    image = {"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo="}}
    first = {"role": "user", "parts": [{"text": paste}]}
    review = {"role": "user", "parts": [{"text": "Review this code"}]}

    def judged_as_review(*contents):
        data = _compress(
            client,
            {"model": "gemini-2.5-pro", "contents": list(contents)},
            mode=None,
            compress_user_messages=True,
            protect_recent=0,
        )
        return any("analysis_context" in t for t in data["transforms_applied"])

    assert judged_as_review(first, review)
    assert not judged_as_review(first)
    assert not judged_as_review(first, {"role": "model", "parts": [image]}, review)


@pytest.mark.skipif(not _check_tree_sitter_available(), reason="tree-sitter not installed")
@pytest.mark.parametrize("path", ["stateless", "session", "replay"])
def test_tool_output_keeps_its_analysis_verdict_on_later_turns(
    make_headroom_client, monkeypatch, path
):
    """Tool output that reads as code goes out with the same bytes on every
    later turn, whichever /v1/compress path runs, though a later turn, after a
    reply the view leaves out, asks for a review."""
    monkeypatch.setenv("HEADROOM_PREFIX_MODE", "replay" if path == "replay" else "track")
    client = make_headroom_client(disable_kompress=True, code_aware_enabled=True)
    code = "\n\n".join(
        f'def step_{i}(values):\n    """Step {i}."""\n'
        + "\n".join(f"    value_{j} = sum(values) * {j} + {i}" for j in range(12))
        + "\n    return value_11"
        for i in range(20)
    )
    call = {"name": "fetch", "args": {}}
    answer = {"name": "fetch", "response": {"result": code}}
    image = {"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo="}}
    turns = [
        {"role": "user", "parts": [{"text": "Load the module."}]},
        {"role": "model", "parts": [{"functionCall": call}]},
        {"role": "user", "parts": [{"functionResponse": answer}]},
        {"role": "model", "parts": [image]},
        {"role": "user", "parts": [{"text": "Review this code"}]},
        {"role": "model", "parts": [{"text": "Looks fine."}]},
        {"role": "user", "parts": [{"text": "Thanks, what next?"}]},
    ]
    sent = []
    for upto in (3, 5, 7):
        config = {"protect_recent": 0}
        if path == "session":
            config["session_id"] = "conv-verdict"
        body = {
            "model": "gemini-2.5-pro",
            "contents": turns[:upto],
            "config": config,
            "gateway": {"can_relay_response": True},
        }
        resp = client.post("/v1/compress", json=body)
        assert resp.status_code == 200, resp.text
        sent.append(resp.json()["body"]["contents"][2])
    assert sent[0] != turns[2], "nothing was compressed, so the test proves nothing"
    assert sent[1] == sent[0]
    assert sent[2] == sent[0]
