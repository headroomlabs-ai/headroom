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


@pytest.mark.parametrize("depth", [0, 70, 200])
@pytest.mark.parametrize(
    "spelling",
    [
        '{"b":1,"a":"x"}',
        '{"a":"\\u0078","b":1}',
        '{"\\u0061":"x","b":1}',
        '{ "a" : "x" ,\n "b" : 1 }',
    ],
)
def test_the_tools_and_history_digests_are_of_the_value_at_any_depth(depth, spelling):
    def read(obj: str) -> tuple:
        nested = "[" * depth + obj + "]" * depth
        body = (
            '{"tools":[{"name":"deep","input_schema":{"type":"object",'
            f'"properties":{{"p":{nested}}}}}}}],"messages":['
            '{"role":"user","content":"hi"},{"role":"assistant","content":'
            f'[{{"type":"tool_use","id":"t1","name":"f","input":{{"v":{nested}}}}}]}}]}}'
        ).encode()
        json.loads(body)
        found = core.turn_features(body, body, "anthropic")
        return found["tools_digest"], found["history_digests"]

    original = read('{"a":"x","b":1}')

    assert read(spelling) == original
    assert read('{"a":"y","b":1}') != original


@pytest.mark.parametrize(
    ("one", "other", "same"),
    [
        ("18446744073709551616", "18446744073709551617", False),
        ("18446744073709551616", "18446744073709551616.0", False),
        ("0.123456789012345678901", "0.123456789012345678902", False),
        ("18446744073709551616.0", "1.8446744073709551616e19", True),
        ("100.0", "1E+2", True),
    ],
)
def test_the_tools_and_history_digests_are_of_the_exact_number(one, other, same):
    def read(number: str) -> tuple:
        body = (
            '{"tools":[{"name":"f","input_schema":{"default":' + number + "}}],"
            '"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":'
            '[{"type":"tool_use","id":"t1","name":"f","input":{"v":' + number + "}}]}]}"
        ).encode()
        found = core.turn_features(body, body, "anthropic")
        return found["tools_digest"], found["history_digests"][-1]

    assert [a == b for a, b in zip(read(one), read(other), strict=True)] == [same, same]
