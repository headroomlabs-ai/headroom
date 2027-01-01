"""Compress a repetitive tool result with the packaged Headroom."""

import json

import headroom._core  # noqa: F401  # fail loudly if the Rust extension is missing
from headroom import compress

rows = [{"id": i, "status": "ok", "region": "us-east-1", "latency_ms": 12} for i in range(400)]
messages = [
    {"role": "user", "content": "Which rows failed?"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "query", "arguments": "{}"}}
        ],
    },
    {"role": "tool", "tool_call_id": "c1", "content": json.dumps(rows)},
]

result = compress(messages, model="gpt-4o")
print(f"{result.tokens_before} -> {result.tokens_after} tokens")
assert result.tokens_after < result.tokens_before
