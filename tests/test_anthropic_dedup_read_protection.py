"""Anthropic ``/v1/messages``: cross-turn dedup never folds a file read (#5064).

The fold pointer, ``[↑NL same as msg M: 'anchor']``, names Headroom's message
index, which Claude Code never shows the model, and carries no CCR hash. A
re-read ``Read`` result therefore has to reach the provider byte-identical.
Other repeated tool output (here a repeated ``git diff``) still folds.

Drives the real handler through a TestClient with dedup on (``HEADROOM_DEDUPE=1``,
what the default ``coding`` profile sets) and inspects the upstream request body.
"""

from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from headroom.proxy.server import ProxyConfig, create_app  # noqa: E402

_SOURCE = ["<?php", "", "final class ReportExporter", "{"]
_SOURCE += [f"    private int $field{n} = {n}; // exporter column {n}" for n in range(1, 21)]
_SOURCE += ["}"]
# Claude Code's Read output: right-aligned line number, tab, line.
_READ = "\n".join(f"{n:>6}\t{line}" for n, line in enumerate(_SOURCE, start=1))
_DIFF = "diff --git a/lib/ReportExporter.php b/lib/ReportExporter.php\n" + "\n".join(
    f"+    private int $field{n} = {n}; // exporter column {n}" for n in range(1, 21)
)


def _tool_use(tool_id: str, name: str, tool_input: dict) -> dict:
    block = {"type": "tool_use", "id": tool_id, "name": name, "input": tool_input}
    return {"role": "assistant", "content": [block]}


def _tool_result(tool_id: str, text: str) -> dict:
    block = {
        "type": "tool_result",
        "tool_use_id": tool_id,
        "content": [{"type": "text", "text": text}],
    }
    return {"role": "user", "content": [block]}


def _messages(second_read: str = _READ) -> list[dict]:
    read_input = {"file_path": "/repo/lib/ReportExporter.php"}
    return [
        {"role": "user", "content": "Review the exporter change."},
        _tool_use("t1", "Read", read_input),
        _tool_result("t1", _READ),
        _tool_use("t2", "Bash", {"command": "git diff"}),
        _tool_result("t2", _DIFF),
        {"role": "assistant", "content": "Found one issue; please fix it."},
        {"role": "user", "content": "Fixed, please review again."},
        _tool_use("t3", "Read", read_input),
        _tool_result("t3", second_read),
        _tool_use("t4", "Bash", {"command": "git diff"}),
        _tool_result("t4", _DIFF),
        {"role": "assistant", "content": "Looks right now."},
        {"role": "user", "content": "Anything else?"},
    ]


def _forwarded_tool_results(monkeypatch, messages: list[dict]) -> dict[str, str]:
    """POST the conversation and return {tool_use_id: text} as sent upstream."""
    monkeypatch.setenv("HEADROOM_DEDUPE", "1")  # before create_app: read at router init
    captured: list[dict] = []

    async def fake_retry(method, url, headers, body, *args, **kwargs):
        captured.append(body)
        payload = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5",
            "content": [{"type": "text", "text": "done"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 100, "output_tokens": 5},
        }
        return httpx.Response(200, json=payload, headers={"content-type": "application/json"})

    config = ProxyConfig(optimize=True, cache_enabled=False, rate_limit_enabled=False)
    with TestClient(create_app(config)) as client:
        client.app.state.proxy._retry_request = fake_retry
        resp = client.post(
            "/v1/messages",
            json={"model": "claude-sonnet-4-5", "max_tokens": 64, "messages": messages},
            headers={"x-api-key": "sk-ant-test", "anthropic-version": "2023-06-01"},
        )
    assert resp.status_code == 200, resp.text
    assert captured, "upstream send was not captured"
    return {
        block["tool_use_id"]: block["content"][0]["text"]
        for message in captured[0]["messages"]
        if isinstance(message["content"], list)
        for block in message["content"]
        if block.get("type") == "tool_result"
    }


def test_repeated_read_is_forwarded_byte_identical(monkeypatch):
    sent = _forwarded_tool_results(monkeypatch, _messages())

    assert sent["t1"] == _READ
    assert sent["t3"] == _READ  # was: [↑25L same as msg 2: '1\t<?php']


def test_reread_after_an_edit_is_not_stitched_from_pointers(monkeypatch):
    edited = _READ.replace("$field20 = 20;", "$field20 = 21;")
    assert edited != _READ

    sent = _forwarded_tool_results(monkeypatch, _messages(second_read=edited))

    assert sent["t3"] == edited


def test_repeated_bash_output_still_folds(monkeypatch):
    sent = _forwarded_tool_results(monkeypatch, _messages())

    assert sent["t2"] == _DIFF  # keep-earliest: the referenced copy is intact
    assert sent["t4"].startswith("[↑")
    assert len(sent["t4"]) < len(_DIFF)
