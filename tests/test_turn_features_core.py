"""The `turn_features` binding answers from the bytes, not the objects holding them."""

import json

import pytest

core = pytest.importorskip("headroom._core")


def test_a_call_answered_again_past_the_sample_folds_the_same_for_equal_bytes():
    outputs = [
        {"type": "function_call_output", "call_id": f"c{i}", "output": f"out {i}"}
        for i in range(256)
    ]
    outputs.append({"type": "function_call_output", "call_id": "c0", "output": "out 0"})
    body = json.dumps({"previous_response_id": "resp_1", "input": outputs}).encode()

    same_object = core.turn_features(body, body, "openai_responses")
    equal_copy = core.turn_features(body, bytes(bytearray(body)), "openai_responses")

    assert same_object["folds"] == equal_copy["folds"]
    assert len(same_object["folds"]) == 256


def test_a_deep_tool_schema_keeps_the_tools_digest_across_layouts():
    schema: dict = {"type": "string"}
    for _ in range(140):
        schema = {"type": "array", "items": schema}
    body = {
        "tools": [
            {"name": "deep", "input_schema": schema},
            {"name": "Bash", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
        ],
        "messages": [{"role": "user", "content": "hi"}],
    }
    compact = json.dumps(body, separators=(",", ":")).encode()
    pretty = json.dumps(body, indent=2).encode()

    read_compact = core.turn_features(compact, compact, "anthropic")
    read_pretty = core.turn_features(pretty, pretty, "anthropic")

    assert (read_compact["breakpoints"], read_compact["cache_ttl"]) == (1, 2)
    assert read_compact["tools_digest"] == read_pretty["tools_digest"]
