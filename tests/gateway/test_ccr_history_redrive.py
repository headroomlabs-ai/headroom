"""The gateway response half answers headroom_retrieve from the /v1/compress body.

The re-drive may run where the CCR store no longer holds the original (another
replica, a restart, a TTL expiry); the client's original request still does.
"""

from __future__ import annotations

import json
from typing import Any

from headroom.cache.compression_store import get_compression_store
from tests.gateway.fake_provider import openai_text_response, openai_tool_call_response
from tests.test_ccr_history_retrieval import LOGS, MARKER


def test_gateway_redrive_serves_retrieval_from_the_compress_request(
    make_gateway, fake_provider
) -> None:
    body = {
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": "why did job 9999 fail?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": LOGS},
            {"role": "user", "content": "show me the full log line for job 9999"},
        ],
    }

    def retrieve(call: Any) -> dict[str, Any]:
        get_compression_store().clear()  # the response half lands on a replica without it
        hash_key = MARKER.search(json.dumps(call.messages)).group(1)
        return openai_tool_call_response("headroom_retrieve", {"hash": hash_key}, call_id="call_r")

    fake_provider.script([retrieve, openai_text_response("found it")])
    result = make_gateway(compress_mode="ccr").turn(body, "history-ccr")

    assert result.final_status == 200, result.fail_open_reason
    redriven = fake_provider.calls[1].messages[-1]
    assert redriven["tool_call_id"] == "call_r"
    assert json.loads(redriven["content"])["original_content"] == LOGS


def test_gateway_redrive_answers_a_miss_when_history_indexing_fails(
    make_gateway, fake_provider, monkeypatch
) -> None:
    from headroom.ccr.history_index import HistoryIndex

    def _broken(self: Any, hash_key: str) -> str | None:
        raise ValueError("md5 disabled")

    monkeypatch.setattr(HistoryIndex, "get", _broken)
    body = {
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": "why did job 9999 fail?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": LOGS},
            {"role": "user", "content": "show me the full log line for job 9999"},
        ],
    }

    def retrieve(call: Any) -> dict[str, Any]:
        get_compression_store().clear()
        hash_key = MARKER.search(json.dumps(call.messages)).group(1)
        return openai_tool_call_response("headroom_retrieve", {"hash": hash_key}, call_id="call_r")

    fake_provider.script([retrieve, openai_text_response("found it")])
    result = make_gateway(compress_mode="ccr").turn(body, "history-ccr-broken")

    assert result.final_status == 200, result.fail_open_reason
    redriven = fake_provider.calls[1].messages[-1]
    assert redriven["tool_call_id"] == "call_r"
    assert "error" in json.loads(redriven["content"])
