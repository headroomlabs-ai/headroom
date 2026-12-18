"""A request that offers no retrieval tool goes out without CCR markers."""

from __future__ import annotations

import asyncio
import copy
import json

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


def _run_executor(payload: dict) -> tuple:
    """Run the Responses compression entry point with a compressor that cuts the log."""
    handler = object.__new__(OpenAIHandlerMixin)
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
            payload, model="gpt-test", request_id="req-1"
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
