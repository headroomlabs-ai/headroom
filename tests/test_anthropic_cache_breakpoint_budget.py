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
    return _forward_turns([body])[0]


def _forward_turns(
    bodies: list[dict[str, Any]],
    mode: str = "token",
    reply: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    config = ProxyConfig(
        optimize=True,
        mode=mode,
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
                    "content": reply or [{"type": "text", "text": "ok"}],
                    "usage": {"input_tokens": 20, "output_tokens": 2},
                },
            )

        proxy._retry_request = _upstream
        for body in bodies:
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
    assert len(forwarded) == len(bodies)
    return forwarded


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


def test_replay_mode_merged_checkpoint_is_kept_over_a_generated_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Prefix replay strips markers before compressing, so Kompress-lite merges
    # a two-part result marked on its first part; the restored 1h marker on the
    # merged part is the client's fourth breakpoint and must not be dropped.
    monkeypatch.setenv("HEADROOM_PREFIX_MODE", "replay")
    monkeypatch.setenv("HEADROOM_LITE", "1")
    one_hour = {"type": "ephemeral", "ttl": "1h"}
    system = [
        {"type": "text", "text": f"System section {i}. " * 80, "cache_control": dict(one_hour)}
        for i in range(3)
    ]
    rulers = "\n".join(f"{'=' * 27} step {i} {'=' * 28}" for i in range(400))
    build = f"{rulers}\n=== 400 passed in 0.12s ==="  # Kompress-lite shortens the rulers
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
                            {"type": "text", "text": build, "cache_control": dict(one_hour)},
                            {"type": "text", "text": "exit 0"},
                        ],
                    },
                    {"type": "text", "text": "What failed?"},
                ],
            },
        ],
    }

    sent = _forward(copy.deepcopy(body))

    last = sent["messages"][-1]["content"]
    assert len(last[0]["content"]) == 1, last[0]  # Kompress-lite merged the parts
    counts = count_cache_breakpoints(sent.get("system"), sent.get("messages"), sent.get("tools"))
    assert counts["total"] == 4, counts
    assert [sub.get("cache_control") for sub in last[0]["content"]] == [one_hour]
    assert "cache_control" not in last[-1]


def test_cache_mode_moved_nested_checkpoint_still_gets_a_write_anchor() -> None:
    # Turn 1 forwards a tool result with the client's nested checkpoint. Turn 2
    # the client moves its only checkpoint to an appended tool result: the
    # replayed prefix keeps the old nested marker, the delta's is stripped, and
    # the new suffix still needs a generated write anchor.
    one_hour = {"type": "ephemeral", "ttl": "1h"}
    output = "\n".join(f"line {i}: build step ok" for i in range(400))

    def _result(tool_id: str, marked: bool) -> dict[str, Any]:
        inner: dict[str, Any] = {"type": "text", "text": f"{tool_id} {output}"}
        if marked:
            inner["cache_control"] = dict(one_hour)
        return {"type": "tool_result", "tool_use_id": tool_id, "content": [inner]}

    def _use(tool_id: str) -> dict[str, Any]:
        return {"type": "tool_use", "id": tool_id, "name": "Bash", "input": {"command": "make"}}

    def _call(tool_id: str) -> dict[str, Any]:
        return {"role": "assistant", "content": [_use(tool_id)]}

    first = [
        {"role": "user", "content": [{"type": "text", "text": "Build the project."}]},
        _call("toolu_1"),
        {"role": "user", "content": [_result("toolu_1", marked=True)]},
    ]
    second = [
        *first[:2],
        {"role": "user", "content": [_result("toolu_1", marked=False)]},
        _call("toolu_2"),
        {
            "role": "user",
            "content": [_result("toolu_2", marked=True), {"type": "text", "text": "?"}],
        },
    ]

    sent = _forward_turns(
        [
            {"model": MODEL, "max_tokens": 64, "messages": first},
            {"model": MODEL, "max_tokens": 64, "messages": second},
        ],
        mode="cache",
        # Turn 1's upstream reply is the tool call turn 2 answers, so turn 2
        # is append-only and takes the cache-mode delta path.
        reply=[_use("toolu_2")],
    )[-1]

    last = sent["messages"][-1]["content"]
    marked = [b for b in last if "cache_control" in b] + [
        sub for sub in last[0]["content"] if "cache_control" in sub
    ]
    assert marked, last
    counts = count_cache_breakpoints(sent.get("system"), sent.get("messages"), sent.get("tools"))
    assert counts["total"] <= 4, counts
