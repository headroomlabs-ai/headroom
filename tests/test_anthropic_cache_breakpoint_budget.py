"""The Anthropic handler never forwards more than four cache_control blocks.

Anthropic rejects a request with a fifth breakpoint (HTTP 400). When a client
marks four system blocks and no message, the handler's own message breakpoint
(``normalize_message_cache_control``'s fallback) used to go out as the fifth.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

pytest.importorskip("fastapi")

import httpx
from fastapi.testclient import TestClient

from headroom.proxy.helpers import count_cache_breakpoints
from headroom.proxy.server import ProxyConfig, create_app

MODEL = "claude-haiku-4-5-20251001"


def _forward(body: dict[str, Any]) -> dict[str, Any]:
    config = ProxyConfig(
        optimize=True,
        mode="token",
        cache_enabled=True,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
    )
    forwarded: list[dict[str, Any]] = []
    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy

        async def _upstream(method, url, headers, body, stream=False, **kwargs):  # noqa: ANN001
            forwarded.append(copy.deepcopy(body))
            return httpx.Response(
                200,
                json={
                    "id": "msg_x",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "ok"}],
                    "usage": {"input_tokens": 20, "output_tokens": 2},
                },
            )

        proxy._retry_request = _upstream
        response = client.post(
            "/v1/messages",
            headers={
                "x-api-key": "test-key",
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json=body,
        )
    assert response.status_code == 200, response.text
    assert len(forwarded) == 1
    return forwarded[0]


def test_four_client_system_breakpoints_and_no_message_breakpoint_stay_at_four() -> None:
    system = [
        {
            "type": "text",
            "text": f"System section {i}. " * 80,
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
        }
        for i in range(4)
    ]
    shell_output = "\n".join(f"line {i}: build step ok" for i in range(400))
    body = {
        "model": MODEL,
        "max_tokens": 64,
        "system": system,
        "tools": [
            {
                "name": "Bash",
                "description": "Run a shell command",
                "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}},
            }
        ],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Build the project."}]},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "Bash",
                        "input": {"command": "make"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": shell_output}
                ],
            },
        ],
    }

    sent = _forward(copy.deepcopy(body))

    counts = count_cache_breakpoints(sent.get("system"), sent.get("messages"), sent.get("tools"))
    assert counts["total"] <= 4, counts
    # The client's own breakpoints win over the one the handler generated.
    assert [b.get("cache_control") for b in sent["system"]] == [
        {"type": "ephemeral", "ttl": "1h"}
    ] * 4


def test_nested_tool_result_checkpoint_is_kept_over_a_generated_one() -> None:
    one_hour = {"type": "ephemeral", "ttl": "1h"}
    system = [
        {"type": "text", "text": f"System section {i}. " * 80, "cache_control": dict(one_hour)}
        for i in range(3)
    ]
    shell_output = "\n".join(f"line {i}: build step ok" for i in range(400))
    body = {
        "model": MODEL,
        "max_tokens": 64,
        "system": system,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Build the project."}]},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "Bash",
                        "input": {"command": "make"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [
                            {"type": "text", "text": shell_output, "cache_control": dict(one_hour)}
                        ],
                    },
                    {"type": "text", "text": "What failed?"},
                ],
            },
        ],
    }

    sent = _forward(copy.deepcopy(body))

    counts = count_cache_breakpoints(sent.get("system"), sent.get("messages"), sent.get("tools"))
    assert counts["total"] == 4, counts
    assert [b.get("cache_control") for b in sent["system"]] == [one_hour] * 3
    last = sent["messages"][-1]["content"]
    assert [sub.get("cache_control") for sub in last[0]["content"]] == [one_hour]
    assert "cache_control" not in last[-1]
