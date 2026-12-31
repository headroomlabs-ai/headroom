"""Proxy-injected memory tool calls never reach a streaming client (GH #2195).

Claude Code streams every request. Before this fix the SSE path forwarded a
``memory_save`` / ``memory_search`` tool_use to the client, which never
declared those tools and answered ``No such tool available``, so saves looked
failed and searches never returned.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from headroom.proxy.memory_tool_stream import (
    MemoryToolStreamFilter,
    MemoryToolStreamOverflowError,
    format_receipt,
)
from headroom.proxy.server import HeadroomProxy

MEMORY_TOOLS = frozenset({"memory_save", "memory_search"})


def _frame(payload: dict[str, Any]) -> bytes:
    return f"event: {payload['type']}\ndata: {json.dumps(payload)}\n\n".encode()


def _sse(blocks: list[dict[str, Any]], stop_reason: str, *, input_tokens: int = 10) -> bytes:
    """An Anthropic SSE response carrying ``blocks``."""
    frames = [
        _frame(
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-test",
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": input_tokens, "output_tokens": 1},
                },
            }
        )
    ]
    for index, block in enumerate(blocks):
        if block["type"] == "text":
            frames.append(
                _frame(
                    {
                        "type": "content_block_start",
                        "index": index,
                        "content_block": {"type": "text", "text": ""},
                    }
                )
            )
            delta = {"type": "text_delta", "text": block["text"]}
        else:
            frames.append(
                _frame(
                    {
                        "type": "content_block_start",
                        "index": index,
                        "content_block": {**block, "input": {}},
                    }
                )
            )
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        frames.append(_frame({"type": "content_block_delta", "index": index, "delta": delta}))
        frames.append(_frame({"type": "content_block_stop", "index": index}))
    frames.append(
        _frame(
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": 5},
            }
        )
    )
    frames.append(_frame({"type": "message_stop"}))
    return b"".join(frames)


def _events(raw: bytes) -> list[dict[str, Any]]:
    return [
        json.loads(line[len("data: ") :])
        for line in raw.decode().splitlines()
        if line.startswith("data: ")
    ]


TEXT = {"type": "text", "text": "Saving that."}
SAVE = {
    "type": "tool_use",
    "id": "toolu_mem",
    "name": "memory_save",
    "input": {"content": "deploy region is ap-southeast-1"},
}
BASH = {"type": "tool_use", "id": "toolu_bash", "name": "Bash", "input": {"command": "ls"}}
NATIVE_VIEW = {
    "type": "tool_use",
    "id": "toolu_native",
    "name": "memory",
    "input": {"command": "view", "path": "/memories/"},
}


def _native_result(content: str) -> dict[str, Any]:
    return {"type": "tool_result", "tool_use_id": "toolu_native", "content": content}


class TestMemoryToolStreamFilter:
    def test_stream_without_memory_calls_is_byte_identical(self) -> None:
        raw = _sse([TEXT, BASH], "tool_use")
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        out = b"".join(flt.feed(raw)) + b"".join(flt.closing_frames())
        assert out == raw
        assert not flt.hid_tool_calls

    def test_byte_at_a_time_feed_matches_one_shot(self) -> None:
        raw = _sse([TEXT, SAVE], "tool_use")
        one_shot = MemoryToolStreamFilter(MEMORY_TOOLS)
        expected = b"".join(one_shot.feed(raw)) + b"".join(one_shot.closing_frames())
        trickle = MemoryToolStreamFilter(MEMORY_TOOLS)
        got = b"".join(b"".join(trickle.feed(raw[i : i + 1])) for i in range(len(raw)))
        got += b"".join(trickle.closing_frames())
        assert got == expected

    def test_memory_tool_use_is_withheld_and_turn_ends(self) -> None:
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        forwarded = _events(b"".join(flt.feed(_sse([TEXT, SAVE], "tool_use"))))
        assert not any(e.get("content_block", {}).get("type") == "tool_use" for e in forwarded)
        assert not any(e["type"] in ("message_delta", "message_stop") for e in forwarded)
        assert flt.hidden_tool_names == ["memory_save"]
        assert flt.stop_reason == "tool_use"

        tail = _events(b"".join(flt.closing_frames()))
        assert [e["type"] for e in tail] == ["message_delta", "message_stop"]
        assert tail[0]["delta"]["stop_reason"] == "end_turn"

    def test_blocks_after_a_hidden_call_are_reindexed(self) -> None:
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        forwarded = _events(b"".join(flt.feed(_sse([SAVE, TEXT], "end_turn"))))
        assert {e["index"] for e in forwarded if "index" in e} == {0}
        assert flt.next_index == 1

    def test_continuation_round_extends_the_open_message(self) -> None:
        flt = MemoryToolStreamFilter(MEMORY_TOOLS, index_offset=1, forward_message_start=False)
        forwarded = _events(b"".join(flt.feed(_sse([TEXT], "end_turn"))))
        assert forwarded[0]["type"] == "content_block_start"
        assert {e["index"] for e in forwarded if "index" in e} == {1}

    @pytest.mark.parametrize("separator", ["\u0085", "\u2028", "\u2029"])
    def test_continuation_reindexes_text_with_unicode_line_separator(self, separator: str) -> None:
        flt = MemoryToolStreamFilter(MEMORY_TOOLS, index_offset=2, forward_message_start=False)
        start = {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        }
        delta = {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": f"before{separator}after"},
        }
        raw = b"".join(
            f"event: {payload['type']}\r\ndata: {json.dumps(payload, ensure_ascii=False)}\r\n\r\n".encode()
            for payload in (start, delta)
        )

        forwarded = _events(b"".join(flt.feed(raw)))

        assert [event["index"] for event in forwarded] == [2, 2]
        assert forwarded[1]["delta"]["text"] == f"before{separator}after"

    def test_client_tool_alongside_memory_call_keeps_tool_use_stop(self) -> None:
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        forwarded = _events(b"".join(flt.feed(_sse([SAVE, BASH], "tool_use"))))
        names = [e["content_block"].get("name") for e in forwarded if "content_block" in e]
        assert names == ["Bash"]
        assert flt.visible_tool_use
        tail = _events(b"".join(flt.closing_frames()))
        assert tail[0]["delta"]["stop_reason"] == "tool_use"

    def test_client_declared_memory_tool_is_not_withheld(self) -> None:
        flt = MemoryToolStreamFilter(frozenset({"memory_search"}))
        forwarded = _events(b"".join(flt.feed(_sse([SAVE], "tool_use"))))
        assert any(e.get("content_block", {}).get("name") == "memory_save" for e in forwarded)
        assert not flt.hid_tool_calls


def _proxy(upstream_bodies: list[bytes], tool_results: list[dict[str, Any]]) -> HeadroomProxy:
    proxy = object.__new__(HeadroomProxy)
    proxy.http_client = MagicMock(spec=httpx.AsyncClient)
    proxy.metrics = MagicMock()
    proxy.metrics.record_request = AsyncMock(return_value=None)
    proxy.metrics.record_failed = AsyncMock(return_value=None)
    proxy.cost_tracker = MagicMock()
    proxy.cost_tracker.estimate_cost.return_value = 0.0
    proxy.stats = {
        "requests_total": 0,
        "requests_optimized": 0,
        "tokens": {"original": 0, "optimized": 0, "saved": 0},
        "cost": {"total_usd": 0, "savings_usd": 0},
        "errors": 0,
        "active_requests": 0,
        "requests_per_model": {},
    }
    proxy._config = MagicMock()
    proxy._config.ccr_inject_tool = False
    proxy._config.retry_max_attempts = 1
    proxy.config = proxy._config
    proxy.memory_handler = MagicMock()
    proxy.memory_handler.handle_memory_tool_calls = AsyncMock(return_value=tool_results)

    responses = []
    for raw in upstream_bodies:
        response = MagicMock()
        response.headers = httpx.Headers({"content-type": "text/event-stream"})
        response.status_code = 200

        async def aiter_bytes(raw: bytes = raw):
            # Split mid-frame so the filter has to reassemble events.
            yield raw[:37]
            yield raw[37:]

        response.aiter_bytes = aiter_bytes
        response.aclose = AsyncMock()
        responses.append(response)
    proxy.http_client.build_request = MagicMock(return_value=MagicMock())
    proxy.http_client.send = AsyncMock(side_effect=responses)
    return proxy


async def _client_view(proxy: HeadroomProxy, **kwargs: Any) -> list[dict[str, Any]]:
    return _events(await _client_raw(proxy, **kwargs))


async def _client_raw(proxy: HeadroomProxy, **kwargs: Any) -> bytes:
    result = await proxy._stream_response(
        url="https://api.anthropic.com/v1/messages",
        headers={"x-api-key": "sk-test"},
        body={
            "model": "claude-test",
            "max_tokens": 100,
            "stream": True,
            "messages": [{"role": "user", "content": "remember the deploy region"}],
        },
        provider="anthropic",
        model="claude-test",
        request_id="test-mem",
        original_tokens=10,
        optimized_tokens=10,
        tokens_saved=0,
        transforms_applied=[],
        tags={},
        optimization_latency=0.0,
        memory_user_id="user-1",
        **kwargs,
    )
    return b"".join([chunk async for chunk in result.body_iterator])


SAVE_RESULT = [
    {
        "type": "tool_result",
        "tool_use_id": "toolu_mem",
        "content": '{"status":"saved","memory_id":"7f58fdac1234"}',
    }
]


class TestMemoryReceipts:
    """The client's history records that a hidden call ran (GH #4888)."""

    def test_format_receipt_names_each_call_and_result(self) -> None:
        from headroom.proxy.memory_tool_stream import format_receipt

        text = format_receipt(
            [SAVE],
            [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_mem",
                    "content": SAVE_RESULT[0]["content"],
                }
            ],
        )
        assert text == "[headroom memory] memory_save ok id=7f58fdac"

    def test_format_receipt_reports_a_call_with_no_result_as_skipped(self) -> None:
        from headroom.proxy.memory_tool_stream import format_receipt

        assert format_receipt([SAVE], []) == "[headroom memory] memory_save skipped"

    @pytest.mark.asyncio
    async def test_one_receipt_names_calls_across_continuation_rounds(self) -> None:
        # Round 1 calls memory_save, round 2 calls memory_search, then the
        # model answers. The client sees one receipt naming both.
        search = {
            "type": "tool_use",
            "id": "toolu_search",
            "name": "memory_search",
            "input": {"query": "deploy region"},
        }
        search_result = {
            "type": "tool_result",
            "tool_use_id": "toolu_search",
            "content": '{"status":"found","count":2}',
        }
        proxy = _proxy(
            [
                _sse([SAVE], "tool_use"),
                _sse([search], "tool_use"),
                _sse([{"type": "text", "text": "Done."}], "end_turn"),
            ],
            SAVE_RESULT,
        )
        proxy.memory_handler.handle_memory_tool_calls = AsyncMock(
            side_effect=[SAVE_RESULT, [search_result]]
        )
        proxy._config.memory_tool_receipts = "text"
        events = await _client_view(proxy, server_memory_tool_names=MEMORY_TOOLS)

        texts = [
            e["delta"]["text"]
            for e in events
            if e["type"] == "content_block_delta" and "text" in e["delta"]
        ]
        assert texts == [
            "Done.",
            "[headroom memory] memory_save ok id=7f58fdac; memory_search found 2",
        ]

    @pytest.mark.asyncio
    async def test_receipt_keeps_block_indices_contiguous(self) -> None:
        proxy = _proxy(
            [
                _sse([TEXT, SAVE], "tool_use"),
                _sse([{"type": "text", "text": "Saved."}], "end_turn"),
            ],
            SAVE_RESULT,
        )
        proxy._config.memory_tool_receipts = "text"
        events = await _client_view(proxy, server_memory_tool_names=MEMORY_TOOLS)

        starts = [e["index"] for e in events if e["type"] == "content_block_start"]
        assert starts == [0, 1, 2]

    def test_format_receipt_is_none_without_calls(self) -> None:
        from headroom.proxy.memory_tool_stream import format_receipt

        assert format_receipt([], []) is None

    def test_receipt_block_is_a_contiguous_text_block(self) -> None:
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        flt.feed(_sse([TEXT, SAVE], "tool_use"))
        frames = flt.receipt_frames("[headroom memory] memory_save ok")
        events = _events(b"".join(frames))
        assert [e["type"] for e in events] == [
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
        ]
        # The hidden block was index 1 upstream; the receipt takes the client
        # index the hidden block would have, so indices stay contiguous.
        assert {e["index"] for e in events} == {1}
        assert events[1]["delta"]["text"] == "[headroom memory] memory_save ok"
        assert flt.next_index == 2

    def test_receipt_frames_are_empty_without_text(self) -> None:
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        assert flt.receipt_frames(None) == []

    @pytest.mark.asyncio
    async def test_client_sees_a_receipt_for_the_hidden_save(self) -> None:
        proxy = _proxy(
            [
                _sse([TEXT, SAVE], "tool_use"),
                _sse([{"type": "text", "text": "Saved."}], "end_turn"),
            ],
            SAVE_RESULT,
        )
        proxy._config.memory_tool_receipts = "text"
        events = await _client_view(proxy, server_memory_tool_names=MEMORY_TOOLS)

        texts = [e["delta"]["text"] for e in events if e["type"] == "content_block_delta"]
        assert texts == ["Saving that.", "Saved.", "[headroom memory] memory_save ok id=7f58fdac"]
        # Receipt is the last block, before the held tail.
        assert [e["type"] for e in events][-5:] == [
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ]

    @pytest.mark.asyncio
    async def test_receipts_off_leaves_the_stream_clean(self) -> None:
        proxy = _proxy(
            [
                _sse([TEXT, SAVE], "tool_use"),
                _sse([{"type": "text", "text": "Saved."}], "end_turn"),
            ],
            SAVE_RESULT,
        )
        proxy._config.memory_tool_receipts = "off"
        events = await _client_view(proxy, server_memory_tool_names=MEMORY_TOOLS)

        texts = [e["delta"]["text"] for e in events if e["type"] == "content_block_delta"]
        assert texts == ["Saving that.", "Saved."]

    @pytest.mark.asyncio
    async def test_receipt_is_emitted_when_the_round_also_called_a_client_tool(self) -> None:
        proxy = _proxy([_sse([SAVE, BASH], "tool_use")], SAVE_RESULT)
        proxy._config.memory_tool_receipts = "text"
        events = await _client_view(proxy, server_memory_tool_names=MEMORY_TOOLS)

        texts = [
            e["delta"]["text"]
            for e in events
            if e["type"] == "content_block_delta" and "text" in e["delta"]
        ]
        assert texts == ["[headroom memory] memory_save ok id=7f58fdac"]
        assert [e["delta"]["stop_reason"] for e in events if e["type"] == "message_delta"] == [
            "tool_use"
        ]

    @pytest.mark.asyncio
    async def test_finalizer_sees_the_receipt_block(self) -> None:
        proxy = _proxy(
            [
                _sse([TEXT, SAVE], "tool_use"),
                _sse([{"type": "text", "text": "Saved."}], "end_turn"),
            ],
            SAVE_RESULT,
        )
        proxy._config.memory_tool_receipts = "text"
        proxy._finalize_stream_response = AsyncMock(return_value=None)
        await _client_view(proxy, server_memory_tool_names=MEMORY_TOOLS)

        finalized = proxy._finalize_stream_response.await_args.kwargs["parsed_response"]
        texts = [b.get("text") for b in finalized["content"]]
        assert texts[-1] == "[headroom memory] memory_save ok id=7f58fdac"


RETRIEVE = {
    "type": "tool_use",
    "id": "toolu_ccr",
    "name": "headroom_retrieve",
    "input": {"hash": "abc123"},
}
RETRIEVE_RESULT = {
    "type": "tool_result",
    "tool_use_id": "toolu_ccr",
    "content": '{"status":"found","count":1}',
}


class _StubCCRHandler:
    """Serves withheld ``headroom_retrieve`` calls, one result each."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def serve_withheld_retrievals(
        self, tool_calls: list[dict[str, Any]], *, history: Any = None, client_calls: int = 0
    ) -> list[dict[str, Any]]:
        self.calls.append(tool_calls[0])
        return [RETRIEVE_RESULT]


class TestMemoryReceiptsWithRetrievalAndClientTool:
    """A round that saves, retrieves and calls a client tool at once (GH #4888).

    Main holds client tool calls during a retrieval and drops the unrun ones in
    the continuation; the receipt must ride along without disturbing that, stay
    the client's last block, and keep indices contiguous.
    """

    def _proxy(self, receipts: str) -> HeadroomProxy:
        proxy = _proxy(
            [
                _sse([TEXT, SAVE, RETRIEVE, BASH], "tool_use"),
                _sse([{"type": "text", "text": "Done."}], "end_turn"),
            ],
            SAVE_RESULT,
        )
        proxy._config.memory_tool_receipts = receipts
        proxy.ccr_response_handler = _StubCCRHandler()
        return proxy

    @pytest.mark.asyncio
    async def test_receipt_trails_a_mixed_round_and_the_client_call_is_dropped(
        self,
    ) -> None:
        proxy = self._proxy("text")
        events = await _client_view(
            proxy, server_memory_tool_names=MEMORY_TOOLS, serve_ccr_retrieval=True
        )

        texts = [
            e["delta"]["text"]
            for e in events
            if e["type"] == "content_block_delta" and "text" in e["delta"]
        ]
        assert texts == ["Saving that.", "Done.", "[headroom memory] memory_save ok id=7f58fdac"]
        # The receipt is the client's last block; indices stay contiguous.
        assert [e["index"] for e in events if e["type"] == "content_block_start"] == [0, 1, 2]
        # The retrieval ran; the unrun client call did not reach the client.
        assert proxy.ccr_response_handler.calls == [RETRIEVE]
        assert not any(e.get("content_block", {}).get("name") == "Bash" for e in events)
        assert not any(
            e.get("content_block", {}).get("name") == "headroom_retrieve" for e in events
        )
        # The continuation carries both proxy results and drops the client call.
        continuation = json.loads(
            proxy.http_client.build_request.call_args_list[1].kwargs["content"]
        )
        assistant, tool_result = continuation["messages"][-2:]
        assert [b["name"] for b in assistant["content"] if b["type"] == "tool_use"] == [
            "memory_save",
            "headroom_retrieve",
        ]
        assert [b["tool_use_id"] for b in tool_result["content"]] == [
            "toolu_mem",
            "toolu_ccr",
        ]

    @pytest.mark.asyncio
    async def test_receipts_off_keeps_the_mixed_round_identical(self) -> None:
        proxy = self._proxy("off")
        events = await _client_view(
            proxy, server_memory_tool_names=MEMORY_TOOLS, serve_ccr_retrieval=True
        )

        texts = [
            e["delta"]["text"]
            for e in events
            if e["type"] == "content_block_delta" and "text" in e["delta"]
        ]
        assert texts == ["Saving that.", "Done."]
        assert [e["index"] for e in events if e["type"] == "content_block_start"] == [0, 1]
        assert proxy.ccr_response_handler.calls == [RETRIEVE]
        assert not any(e.get("content_block", {}).get("name") == "Bash" for e in events)

    @pytest.mark.asyncio
    async def test_held_client_tool_precedes_the_receipt_for_client_and_finalizer(
        self,
    ) -> None:
        """Receipt ordering matches tracked history when a client tool is held.

        With retrieval serving on, a round of memory_save + Bash and no
        retrieval returns to the client without continuing, so the filter
        releases Bash at close. The receipt must come after it: the client's
        block order and the tracked history the prefix tracker compares against
        must be identical, or the next turn's prefix match diverges.
        """
        proxy = _proxy([_sse([SAVE, BASH], "tool_use")], SAVE_RESULT)
        proxy._config.memory_tool_receipts = "text"
        proxy.ccr_response_handler = _StubCCRHandler()
        proxy._finalize_stream_response = AsyncMock(return_value=None)
        events = await _client_view(
            proxy, server_memory_tool_names=MEMORY_TOOLS, serve_ccr_retrieval=True
        )

        # What the client saw, index by index: a tool name, or the text it
        # accumulated for a text block (the receipt arrives as deltas).
        started: dict[int, str] = {}
        for e in events:
            if e["type"] == "content_block_start":
                block = e["content_block"]
                started[e["index"]] = block.get("name") or ""
            elif e["type"] == "content_block_delta" and "text" in e.get("delta", {}):
                started[e["index"]] = started.get(e["index"], "") + e["delta"]["text"]
        client_order = [started[i] for i in sorted(started)]

        finalized = proxy._finalize_stream_response.await_args.kwargs["parsed_response"]
        history_order = [
            b["name"] if b["type"] == "tool_use" else b["text"] for b in finalized["content"]
        ]

        # The client received Bash before the receipt...
        assert client_order == ["Bash", "[headroom memory] memory_save ok id=7f58fdac"]
        # ...which is exactly the order tracked for the next turn's prefix match.
        assert history_order == client_order
        assert proxy.ccr_response_handler.calls == []


class TestNativeMemoryReceipts:
    """Native memory tools answer in prose; the receipt keeps the outcome."""

    def _runs(self, content: str, command: str) -> str | None:
        from headroom.proxy.memory_tool_stream import format_receipt

        call = {
            "type": "tool_use",
            "id": "toolu_native",
            "name": "memory",
            "input": {"command": command, "path": "/memories/a.txt"},
        }
        result = {"type": "tool_result", "tool_use_id": "toolu_native", "content": content}
        return format_receipt([call], [result])

    def test_native_create_success_names_the_command(self) -> None:
        assert (
            self._runs("File created successfully at: /memories/a.txt", "create")
            == "[headroom memory] memory create ok"
        )

    def test_native_validation_error_is_not_a_success_receipt(self) -> None:
        text = self._runs("Error: file_text is required (the memory content)", "create")
        assert text == "[headroom memory] memory create error"
        assert "ok" not in text

    def test_native_failure_keeps_handler_text_out_of_the_receipt(self) -> None:
        text = self._runs("Error: " + "x" * 300, "create")
        assert text == "[headroom memory] memory create error"
        assert "x" not in text

    def test_native_unsuccessful_replacement_is_not_ok(self) -> None:
        text = self._runs(
            "No replacement was performed, old_str `foo` did not appear verbatim in memories.",
            "str_replace",
        )
        assert text == "[headroom memory] memory str_replace not applied"

    @pytest.mark.parametrize(
        "content",
        [
            "Error searching memories: backend down",
            "Error getting recent memories: backend down",
            "Error listing memories: backend down",
        ],
    )
    def test_native_view_backend_failures_are_not_ok(self, content: str) -> None:
        """The ``view`` helpers drop the bare ``Error:`` prefix (GH #4888).

        ``_semantic_search``, ``_get_recent_memories`` and
        ``_list_all_memories`` answer ``Error searching/getting recent/listing
        memories: ...``, so a receipt matching only ``Error:`` reported those
        backend failures as ``ok``.
        """
        text = self._runs(content, "view")
        assert text == "[headroom memory] memory view error"
        assert "ok" not in text
        assert "backend down" not in text

    def test_native_view_backend_failure_keeps_the_exception_out(self) -> None:
        text = self._runs("Error listing memories: internal-backend-marker", "view")
        assert text == "[headroom memory] memory view error"
        assert "internal-backend-marker" not in text

    def test_native_view_success_is_still_ok(self) -> None:
        assert (
            self._runs("Showing up to 20 memories:\n\n     1\ta memory", "view")
            == "[headroom memory] memory view ok"
        )

    def test_native_success_and_failure_differ(self) -> None:
        assert self._runs("File created successfully at: /memories/a.txt", "create") != self._runs(
            "Error: path is required", "create"
        )

    def test_custom_tool_with_a_non_json_body_does_not_claim_ok(self) -> None:
        """Only the native ``memory`` tool answers in prose.

        A custom ``memory_*`` tool returns JSON; an anomalous non-JSON body is
        not evidence that the call succeeded, so the receipt must not say so.
        """
        from headroom.proxy.memory_tool_stream import format_receipt

        call = {"type": "tool_use", "id": "toolu_custom", "name": "memory_save", "input": {}}
        result = {
            "type": "tool_result",
            "tool_use_id": "toolu_custom",
            "content": "<html>502</html>",
        }
        text = format_receipt([call], [result])
        assert text == "[headroom memory] memory_save done"
        assert "ok" not in text

    @pytest.mark.parametrize(
        ("payload", "expected"),
        [
            ({"status": "found", "count": 3}, "memory_search found 3"),
            ({"status": "updated", "memory_id": "abcdef123456"}, "memory_update ok id=abcdef12"),
            (
                {"status": "deleted", "memory_id": "abcdef123456"},
                "memory_delete deleted id=abcdef12",
            ),
            ({"status": "not_found"}, "memory_delete not_found"),
            ({"status": "ok", "count": 2}, "memory_search ok 2"),
            ({"status": "error", "error": "backend down"}, "memory_save error"),
            ({"status": "queued"}, "memory_save queued"),
            ({"status": ""}, "memory_save done"),
        ],
    )
    def test_json_status_maps_to_a_receipt_phrase(
        self, payload: dict[str, object], expected: str
    ) -> None:
        from headroom.proxy.memory_tool_stream import format_receipt

        name = expected.split()[0]
        call = {"type": "tool_use", "id": "toolu_j", "name": name, "input": {}}
        result = {
            "type": "tool_result",
            "tool_use_id": "toolu_j",
            "content": json.dumps(payload),
        }
        assert format_receipt([call], [result]) == f"[headroom memory] {expected}"


class TestNativeFailureSourceToReceipt:
    """The receipt reads the strings the real view helpers emit on failure.

    Source-tied on purpose: a change to the helpers' failure prose that the
    formatter no longer recognises fails here, not only in a literal-string
    test (GH #4888).
    """

    @staticmethod
    async def _view_failures(tmp_path: Any) -> list[str]:
        """What the three view helpers return when the backend raises."""
        from headroom.proxy.memory_handler import MemoryConfig, MemoryHandler

        class _DownBackend:
            async def search_memories(self, **kwargs: Any) -> Any:
                raise RuntimeError("internal-backend-marker")

        handler = MemoryHandler(
            MemoryConfig(
                enabled=False,
                use_native_tool=True,
                native_memory_dir=str(tmp_path / "native"),
            ),
            agent_type="codex",
        )
        backend = _DownBackend()
        return [
            await handler._semantic_search("x", "u1", backend=backend),
            await handler._get_recent_memories("u1", backend=backend),
            await handler._list_all_memories("u1", backend=backend),
        ]

    @pytest.mark.asyncio
    async def test_view_helper_failures_reach_the_receipt_as_errors(self, tmp_path: Any) -> None:
        from headroom.proxy.memory_tool_stream import format_receipt

        produced = await self._view_failures(tmp_path)
        assert all(text.startswith("Error") for text in produced)

        for content in produced:
            text = format_receipt([NATIVE_VIEW], [_native_result(content)])
            assert text == "[headroom memory] memory view error"
            assert "ok" not in text
            assert "internal-backend-marker" not in text

    @pytest.mark.asyncio
    async def test_backend_text_reaches_neither_the_stream_nor_the_history(
        self, tmp_path: Any
    ) -> None:
        """A raising backend leaves no marker in the SSE or in tracked history."""
        produced = await self._view_failures(tmp_path)
        proxy = _proxy(
            [_sse([TEXT, NATIVE_VIEW, BASH], "tool_use")],
            [_native_result(produced[0])],
        )
        proxy._config.memory_tool_receipts = "text"
        proxy.ccr_response_handler = _StubCCRHandler()
        proxy._finalize_stream_response = AsyncMock(return_value=None)

        raw = await _client_raw(proxy, server_memory_tool_names=frozenset({"memory"}))
        events = _events(raw)

        receipt = "[headroom memory] memory view error"
        assert any(
            e["type"] == "content_block_delta" and e["delta"].get("text") == receipt for e in events
        )
        assert b"internal-backend-marker" not in raw

        finalized = proxy._finalize_stream_response.await_args.kwargs["parsed_response"]
        history = [b.get("text") for b in finalized["content"] if b["type"] == "text"]
        assert "internal-backend-marker" not in json.dumps(history)
        assert receipt in history


class TestStreamingMemoryContinuation:
    @pytest.mark.asyncio
    async def test_memory_call_runs_server_side_and_answer_streams_on(self) -> None:
        proxy = _proxy(
            [
                _sse([TEXT, SAVE], "tool_use"),
                _sse([{"type": "text", "text": "Saved."}], "end_turn"),
            ],
            SAVE_RESULT,
        )
        events = await _client_view(proxy, server_memory_tool_names=MEMORY_TOOLS)

        assert not any(e.get("content_block", {}).get("type") == "tool_use" for e in events)
        assert [e["type"] for e in events].count("message_start") == 1
        texts = [e["delta"]["text"] for e in events if e["type"] == "content_block_delta"]
        assert texts == ["Saving that.", "Saved."]
        starts = [e["index"] for e in events if e["type"] == "content_block_start"]
        assert starts == [0, 1]
        deltas = [e for e in events if e["type"] == "message_delta"]
        assert len(deltas) == 1 and deltas[0]["delta"]["stop_reason"] == "end_turn"
        assert events[-1]["type"] == "message_stop"

        proxy.memory_handler.handle_memory_tool_calls.assert_awaited_once()
        continuation = json.loads(
            proxy.http_client.build_request.call_args_list[1].kwargs["content"]
        )
        assert [m["role"] for m in continuation["messages"]] == ["user", "assistant", "user"]
        assert continuation["messages"][1]["content"][1]["name"] == "memory_save"
        assert continuation["messages"][2]["content"] == SAVE_RESULT

    @pytest.mark.asyncio
    async def test_finalizer_sees_the_message_the_client_received(self) -> None:
        proxy = _proxy(
            [
                _sse([TEXT, SAVE], "tool_use"),
                _sse([{"type": "text", "text": "Saved."}], "end_turn"),
            ],
            SAVE_RESULT,
        )
        proxy._finalize_stream_response = AsyncMock(return_value=None)
        await _client_view(proxy, server_memory_tool_names=MEMORY_TOOLS)

        finalized = proxy._finalize_stream_response.await_args.kwargs["parsed_response"]
        assert [b.get("text") for b in finalized["content"]] == ["Saving that.", "Saved."]
        # The turn's usage now sums two model requests; the finalizer is told
        # how many extra ones so the outcome can say so (`continuation_rounds`).
        state = proxy._finalize_stream_response.await_args.kwargs["stream_state"]
        assert state["continuation_rounds"] == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("name", ["memory_search", "memory_list"])
    @pytest.mark.parametrize("client_first", [False, True])
    async def test_mixed_memory_read_reaches_model_before_client_tool(
        self, name: str, client_first: bool
    ) -> None:
        read = {
            "type": "tool_use",
            "id": "read",
            "name": name,
            "input": {"query": "region"} if name == "memory_search" else {},
        }
        blocks = [BASH, read] if client_first else [read, BASH]
        results = [{"type": "tool_result", "tool_use_id": "read", "content": "region: west"}]
        reissued = {**BASH, "id": "after_read"}
        proxy = _proxy([_sse(blocks, "tool_use"), _sse([reissued], "tool_use")], results)

        events = await _client_view(proxy, server_memory_tool_names=frozenset({name}))

        assert proxy.http_client.send.await_count == 2
        messages = json.loads(proxy.http_client.build_request.call_args.kwargs["content"])[
            "messages"
        ]
        assert messages[-2:] == [
            {"role": "assistant", "content": [read]},
            {"role": "user", "content": results},
        ]
        assert [e["content_block"]["id"] for e in events if "content_block" in e] == ["after_read"]
        assert "region: west" not in json.dumps(events)
        proxy.memory_handler.handle_memory_tool_calls.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", [httpx.ReadTimeout("timeout"), httpx.Response(529)])
    async def test_mixed_read_falls_back_to_original_turn_on_send_failure(
        self, failure: Exception | httpx.Response
    ) -> None:
        read = {
            "type": "tool_use",
            "id": "read",
            "name": "memory_search",
            "input": {"query": "region"},
        }
        result = {
            "type": "tool_result",
            "tool_use_id": "read",
            "content": '{"status":"found","count":1}',
        }
        proxy = _proxy([_sse([SAVE, read, BASH], "tool_use")], [*SAVE_RESULT, result])
        proxy._config.memory_tool_receipts = "text"
        first = next(proxy.http_client.send.side_effect)
        proxy.http_client.send = AsyncMock(side_effect=[first, failure])

        events = await _client_view(proxy, server_memory_tool_names=MEMORY_TOOLS)

        assert [
            e["content_block"]["id"]
            for e in events
            if e.get("content_block", {}).get("type") == "tool_use"
        ] == [BASH["id"]]
        assert "memory_save ok id=7f58fdac" in json.dumps(events)
        assert events[-2]["delta"]["stop_reason"] == "tool_use"
        assert events[-1]["type"] == "message_stop"
        proxy.memory_handler.handle_memory_tool_calls.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("published", "empty_stop"), [(False, False), (False, True), (True, False)]
    )
    async def test_mixed_memory_read_sse_error_before_or_after_replacement(
        self, published: bool, empty_stop: bool
    ) -> None:
        read = {**SAVE, "id": "read", "name": "memory_search", "input": {"query": "region"}}
        result = {
            "type": "tool_result",
            "tool_use_id": "read",
            "content": '{"status":"found","count":1}',
        }
        proxy = _proxy([_sse([SAVE, read, BASH], "tool_use")], [*SAVE_RESULT, result])
        proxy._config.memory_tool_receipts = "text"
        first = next(proxy.http_client.send.side_effect)
        error = _frame({"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})

        async def chunks() -> AsyncIterator[bytes]:
            yield _frame({"type": "message_start", "message": {"role": "assistant"}})
            yield _frame({"type": "ping"})
            yield _frame(
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                }
            )
            if published:
                yield _frame(
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": "replacement"},
                    }
                )
            if empty_stop:
                yield b"event: message_stop\n\n"
            yield error[:17]
            yield error[17:]

        continuation = MagicMock()
        continuation.status_code = 200
        continuation.aiter_bytes = chunks
        continuation.aclose = AsyncMock()
        proxy.http_client.send = AsyncMock(side_effect=[first, continuation])
        events = await _client_view(proxy, server_memory_tool_names=MEMORY_TOOLS)

        continuation.aclose.assert_awaited_once()
        proxy.memory_handler.handle_memory_tool_calls.assert_awaited_once()
        ids = [
            e["content_block"]["id"]
            for e in events
            if e.get("content_block", {}).get("type") == "tool_use"
        ]
        if published:
            assert ids == []
            assert "replacement" in json.dumps(events)
            assert any(e["type"] == "error" for e in events)
        else:
            assert ids == [BASH["id"]]
            assert "memory_save ok id=7f58fdac" in json.dumps(events)
            assert not any(e["type"] == "error" for e in events)
            assert events[-2]["delta"]["stop_reason"] == "tool_use"
            assert events[-1]["type"] == "message_stop"

    @pytest.mark.asyncio
    async def test_clean_empty_continuation_does_not_restore_client_call(self) -> None:
        read = {**SAVE, "id": "read", "name": "memory_list", "input": {}}
        result = {"type": "tool_result", "tool_use_id": "read", "content": "[]"}
        proxy = _proxy([_sse([read, BASH], "tool_use"), _sse([], "end_turn")], [result])

        events = await _client_view(proxy, server_memory_tool_names=frozenset({"memory_list"}))

        assert proxy.http_client.send.await_count == 2
        assert BASH["id"] not in json.dumps(events)
        assert events[-2]["delta"]["stop_reason"] == "end_turn"
        assert events[-1]["type"] == "message_stop"

    @pytest.mark.asyncio
    async def test_client_tool_in_same_round_returns_turn_to_client(self) -> None:
        proxy = _proxy([_sse([SAVE, BASH], "tool_use")], SAVE_RESULT)
        events = await _client_view(proxy, server_memory_tool_names=MEMORY_TOOLS)

        names = [e["content_block"].get("name") for e in events if "content_block" in e]
        assert names == ["Bash"]
        assert [e["delta"]["stop_reason"] for e in events if e["type"] == "message_delta"] == [
            "tool_use"
        ]
        assert proxy.http_client.send.await_count == 1
        proxy.memory_handler.handle_memory_tool_calls.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_without_injected_tools_stream_passes_through(self) -> None:
        raw = _sse([TEXT, SAVE], "tool_use")
        proxy = _proxy([raw], SAVE_RESULT)
        proxy.memory_handler.has_memory_tool_calls = MagicMock(return_value=False)
        events = await _client_view(proxy)
        assert events == _events(raw)


class TestRecordedMemoryCalls:
    def test_hidden_call_input_is_rebuilt_from_stream(self) -> None:
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        flt.feed(_sse([TEXT, SAVE], "tool_use"))
        assert flt.hidden_calls() == [SAVE]

    def test_call_with_truncated_input_is_not_run(self) -> None:
        raw = _sse([SAVE], "max_tokens").replace(b'\\"deploy region', b'\\"deploy', 1)
        raw = raw.replace(b'ap-southeast-1\\"}', b"ap-southeast-1", 1)
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        flt.feed(raw)
        assert flt.hid_tool_calls
        assert flt.hidden_calls() == []

    def test_call_whose_block_never_stopped_is_not_run(self) -> None:
        # Complete, valid input, but the stream ends before content_block_stop.
        raw = _sse([SAVE], "tool_use")
        raw = raw[: raw.index(b"event: content_block_stop")]
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        flt.feed(raw)
        assert flt.hid_tool_calls
        assert flt.hidden_calls() == []

    def test_prior_rounds_usage_is_added_to_the_final_delta(self) -> None:
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        flt.feed(_sse([TEXT], "end_turn"))
        tail = _events(b"".join(flt.closing_frames(prior_usage={"output_tokens": 7})))
        assert tail[0]["usage"]["output_tokens"] == 12


async def _drain(gen: Any) -> list[dict[str, Any]]:
    return _events(b"".join([frame async for frame in gen]))


def _continue(
    proxy: HeadroomProxy,
    flt: MemoryToolStreamFilter,
    response: Any,
    stream_state: dict[str, Any] | None = None,
) -> Any:
    body = {"model": "claude-test", "messages": [{"role": "user", "content": "hi"}]}
    return proxy._continue_memory_tool_stream(
        flt,
        response,
        url="https://api.anthropic.com/v1/messages",
        outbound_headers={"x-api-key": "sk-test", "content-length": "1"},
        outbound_bytes=json.dumps(body).encode(),
        memory_user_id="user-1",
        memory_request_ctx=None,
        server_memory_tool_names=MEMORY_TOOLS,
        stream_state={} if stream_state is None else stream_state,
        request_id="test-mem",
    )


class TestContinuationEdgeCases:
    @pytest.mark.asyncio
    async def test_mixed_read_relays_ping_before_waiting_for_more_tool_input(self) -> None:
        read = {**SAVE, "id": "read", "name": "memory_search", "input": {"query": "region"}}
        result = {"type": "tool_result", "tool_use_id": "read", "content": "region: west"}
        proxy = _proxy([], [result])
        raw = _sse([read, BASH], "tool_use")
        flt = MemoryToolStreamFilter(MEMORY_TOOLS, hold_tool_use=True)
        flt.feed(raw)
        response = proxy._parse_sse_to_response(raw.decode(), "anthropic")
        ping = _frame({"type": "ping"})
        resumed = False

        async def chunks() -> AsyncIterator[bytes]:
            nonlocal resumed
            replacement = _sse([{**BASH, "id": "new"}], "tool_use")
            split = replacement.index(b"event: content_block_delta")
            yield replacement[:split] + ping[:7]
            yield ping[7:]
            resumed = True
            yield replacement[split:]

        upstream = MagicMock(status_code=200)
        upstream.aiter_bytes = chunks
        upstream.aclose = AsyncMock()
        proxy.http_client.send = AsyncMock(return_value=upstream)
        stream = _continue(proxy, flt, response)
        assert await anext(stream) == ping
        assert not resumed
        events = await _drain(stream)
        assert resumed
        assert not any(e["type"] == "ping" for e in events)
        assert [e["content_block"]["id"] for e in events if "content_block" in e] == ["new"]

    @pytest.mark.asyncio
    async def test_unrebuilt_round_still_runs_its_memory_calls(self) -> None:
        proxy = _proxy([], SAVE_RESULT)
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        flt.feed(_sse([TEXT, SAVE], "tool_use"))

        events = await _drain(_continue(proxy, flt, None))

        proxy.memory_handler.handle_memory_tool_calls.assert_awaited_once()
        ran = proxy.memory_handler.handle_memory_tool_calls.await_args.args[0]["content"]
        assert ran == [SAVE]
        assert proxy.http_client.send.await_count == 0
        assert events[0]["delta"]["stop_reason"] == "end_turn"

    @pytest.mark.asyncio
    async def test_continuation_keeps_streaming_past_the_buffer_cap(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import headroom.proxy.helpers as helpers

        round_one = _sse([TEXT, SAVE], "tool_use")
        reply = _sse([{"type": "text", "text": "Saved."}], "end_turn")
        proxy = _proxy([reply], SAVE_RESULT)
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        flt.feed(round_one)
        response = proxy._parse_sse_to_response(round_one.decode(), "anthropic")
        # _proxy splits each body in two; the second chunk arrives past the cap.
        monkeypatch.setattr(helpers, "MAX_SSE_BUFFER_SIZE", 16)

        events = await _drain(_continue(proxy, flt, response))

        texts = [e["delta"]["text"] for e in events if e["type"] == "content_block_delta"]
        assert texts == ["Saved."]
        assert [e["type"] for e in events][-2:] == ["message_delta", "message_stop"]

    @pytest.mark.asyncio
    async def test_interrupted_call_is_not_run(self) -> None:
        raw = _sse([TEXT, SAVE], "tool_use")
        raw = raw[: raw.rindex(b"event: content_block_stop")]
        proxy = _proxy([], SAVE_RESULT)
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        flt.feed(raw)

        await _drain(_continue(proxy, flt, None))

        proxy.memory_handler.handle_memory_tool_calls.assert_not_awaited()
        assert proxy.http_client.send.await_count == 0

    @pytest.mark.asyncio
    async def test_continuation_over_the_buffer_cap_is_not_continued_again(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import headroom.proxy.helpers as helpers

        round_one = _sse([TEXT, SAVE], "tool_use")
        proxy = _proxy([_sse([SAVE], "tool_use")], SAVE_RESULT)
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        flt.feed(round_one)
        response = proxy._parse_sse_to_response(round_one.decode(), "anthropic")
        monkeypatch.setattr(helpers, "MAX_SSE_BUFFER_SIZE", 64)

        events = await _drain(_continue(proxy, flt, response))

        assert proxy.http_client.send.await_count == 1
        assert proxy.memory_handler.handle_memory_tool_calls.await_count == 2
        assert [e["type"] for e in events][-2:] == ["message_delta", "message_stop"]
        assert events[-2]["delta"]["stop_reason"] == "end_turn"

    @pytest.mark.asyncio
    async def test_continuation_over_the_buffer_cap_still_bills_its_usage(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import headroom.proxy.helpers as helpers

        round_one = _sse([TEXT, SAVE], "tool_use")
        reply = _sse([{"type": "text", "text": "Saved."}] * 8, "end_turn")
        cap = len(reply) // 2
        assert max(map(len, reply.split(b"\n\n"))) < cap

        async def billed(limit: int) -> dict:
            proxy = _proxy([reply], SAVE_RESULT)
            flt = MemoryToolStreamFilter(MEMORY_TOOLS)
            flt.feed(round_one)
            response = proxy._parse_sse_to_response(round_one.decode(), "anthropic")
            monkeypatch.setattr(helpers, "MAX_SSE_BUFFER_SIZE", limit)
            state: dict = {}
            await _drain(_continue(proxy, flt, response, stream_state=state))
            return {k: v for k, v in state.items() if k.endswith("_tokens")}

        uncapped = await billed(10 * 1024 * 1024)
        assert uncapped["output_tokens"] > 0
        assert await billed(cap) == uncapped

    @pytest.mark.asyncio
    async def test_client_sees_output_usage_of_every_round(self) -> None:
        proxy = _proxy(
            [
                _sse([TEXT, SAVE], "tool_use"),
                _sse([{"type": "text", "text": "Saved."}], "end_turn"),
            ],
            SAVE_RESULT,
        )
        events = await _client_view(proxy, server_memory_tool_names=MEMORY_TOOLS)
        deltas = [e for e in events if e["type"] == "message_delta"]
        assert deltas[0]["usage"]["output_tokens"] == 10


class TestFrameParsingEdgeCases:
    """Frames the filter cannot interpret pass through to the client untouched."""

    @pytest.mark.parametrize(
        "frame",
        [
            b": keep-alive\n\n",
            b"event: ping\n\n",
            b"event: content_block_delta\ndata: {not json\n\n",
            b"event: content_block_delta\ndata: [1, 2]\n\n",
            b'event: ping\ndata: {"type": "ping"}\n\n',
            b'event: content_block_delta\ndata: {"type": "content_block_delta", "index": "0"}\n\n',
        ],
    )
    def test_uninterpretable_frame_is_forwarded_verbatim(self, frame: bytes) -> None:
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        assert flt.feed(frame) == [frame]

    def test_hidden_call_with_non_object_input_is_not_run(self) -> None:
        raw = _sse([SAVE], "tool_use").replace(
            json.dumps(json.dumps(SAVE["input"])).encode(), json.dumps("[1]").encode(), 1
        )
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        flt.feed(raw)
        assert flt.hid_tool_calls
        assert flt.hidden_calls() == []

    def test_hidden_call_with_input_in_its_start_frame(self) -> None:
        raw = b"".join(
            [
                _frame({"type": "content_block_start", "index": 0, "content_block": SAVE}),
                _frame({"type": "content_block_stop", "index": 0}),
            ]
        )
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        assert flt.feed(raw) == []
        assert flt.hidden_calls() == [SAVE]

    def test_other_delta_on_hidden_block_is_withheld(self) -> None:
        raw = b"".join(
            [
                _frame({"type": "content_block_start", "index": 0, "content_block": SAVE}),
                _frame({"type": "content_block_delta", "index": 0, "delta": {"type": "x"}}),
                _frame({"type": "content_block_stop", "index": 0}),
            ]
        )
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        assert flt.feed(raw) == []
        assert flt.hidden_calls() == [SAVE]

    def test_message_delta_without_stop_reason_keeps_none(self) -> None:
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        flt.feed(_frame({"type": "message_delta", "delta": {}, "usage": {"output_tokens": 1}}))
        assert flt.stop_reason is None

    def test_unterminated_trailing_frame_is_dropped(self) -> None:
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        flt.feed(_sse([TEXT], "end_turn"))
        flt.feed(b"event: ping\ndata: {")
        assert b"ping" not in b"".join(flt.closing_frames())

    def test_truncated_hidden_delta_never_reaches_the_client(self) -> None:
        secret = "my private deploy key"
        start = _frame({"type": "content_block_start", "index": 0, "content_block": SAVE})
        delta = _frame(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": f'{{"content": "{secret}'},
            }
        )
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        emitted = flt.feed(start + delta[:-2])  # the stream ends before the terminator
        emitted += flt.closing_frames()
        assert secret.encode() not in b"".join(emitted)
        assert flt.hidden_calls() == []


class TestRetainedByteLimit:
    def test_unterminated_event_stops_growing_at_the_limit(self) -> None:
        flt = MemoryToolStreamFilter(MEMORY_TOOLS, max_retained_bytes=4096)
        chunk = b"event: content_block_delta\ndata: " + b"x" * 1024
        with pytest.raises(MemoryToolStreamOverflowError):
            for _ in range(12):
                flt.feed(chunk)
        assert flt.closing_frames() == []

    def test_oversized_hidden_input_is_dropped_not_run(self) -> None:
        flt = MemoryToolStreamFilter(MEMORY_TOOLS, max_retained_bytes=4096)
        flt.feed(_frame({"type": "content_block_start", "index": 0, "content_block": SAVE}))
        fragment = {"type": "input_json_delta", "partial_json": "y" * 1024}
        with pytest.raises(MemoryToolStreamOverflowError):
            for _ in range(12):
                flt.feed(_frame({"type": "content_block_delta", "index": 0, "delta": fragment}))
        assert not flt.hid_tool_calls
        assert flt.hidden_calls() == []
        assert flt.closing_frames() == []

    def test_inline_hidden_input_counts_against_the_limit(self) -> None:
        flt = MemoryToolStreamFilter(MEMORY_TOOLS, max_retained_bytes=4096)
        block = {**SAVE, "input": {"content": "z" * 20000}}
        with pytest.raises(MemoryToolStreamOverflowError):
            flt.feed(_frame({"type": "content_block_start", "index": 0, "content_block": block}))
        assert not flt.hid_tool_calls

    def test_limit_is_in_bytes_at_the_boundary(self) -> None:
        start = _frame({"type": "content_block_start", "index": 0, "content_block": SAVE})
        snowmen = {"type": "input_json_delta", "partial_json": "\u2603" * 24}
        payload = {"type": "content_block_delta", "index": 0, "delta": snowmen}
        # Raw UTF-8 on the wire: 24 characters, 72 bytes.
        delta = f"event: {payload['type']}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        frames = start + delta.encode()

        MemoryToolStreamFilter(MEMORY_TOOLS, max_retained_bytes=len(frames)).feed(frames)
        with pytest.raises(MemoryToolStreamOverflowError):
            MemoryToolStreamFilter(MEMORY_TOOLS, max_retained_bytes=len(frames) - 1).feed(frames)

    def test_lone_surrogate_in_hidden_input_is_counted(self) -> None:
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        flt.feed(_frame({"type": "content_block_start", "index": 0, "content_block": SAVE}))
        fragment = {"type": "input_json_delta", "partial_json": '{"content": "\ud800"}'}
        frame = _frame({"type": "content_block_delta", "index": 0, "delta": fragment})
        assert flt.feed(frame) == []
        assert flt.feed(_frame({"type": "content_block_stop", "index": 0})) == []
        assert flt.hidden_tool_names == ["memory_save"]

    def test_repeated_hidden_start_replaces_its_charge(self) -> None:
        first = {**SAVE, "input": {"content": "a" * 300}}
        second = {**SAVE, "input": {"content": "b" * 300}}
        start_one = _frame({"type": "content_block_start", "index": 0, "content_block": first})
        start_two = _frame({"type": "content_block_start", "index": 0, "content_block": second})
        stop = _frame({"type": "content_block_stop", "index": 0})
        flt = MemoryToolStreamFilter(MEMORY_TOOLS, max_retained_bytes=len(start_two) + 1)
        flt.feed(start_one)
        flt.feed(stop)
        flt.feed(start_two)
        assert flt.hidden_calls() == []  # the replacement has not stopped yet
        flt.feed(stop)
        assert flt.hidden_calls() == [second]

    def test_frames_within_the_limit_pass(self) -> None:
        raw = _sse([TEXT, SAVE], "tool_use")
        flt = MemoryToolStreamFilter(MEMORY_TOOLS, max_retained_bytes=len(raw))
        flt.feed(raw)
        assert flt.hidden_calls() == [SAVE]


class TestUpstreamErrorFrame:
    def test_anthropic_error_envelope_passes_through(self) -> None:
        from headroom.proxy.handlers.streaming import _upstream_error_frame

        envelope = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
        [event] = _events(_upstream_error_frame(json.dumps(envelope).encode(), "req-1"))
        assert event == envelope

    @pytest.mark.parametrize(
        "body", [b"<html>Bad Gateway</html>", b"\xff\xfe", b'{"detail": "nope"}']
    )
    def test_other_bodies_become_the_public_error(self, body: bytes) -> None:
        from headroom.proxy.handlers.streaming import _upstream_error_frame

        raw = _upstream_error_frame(body, "req-1")
        assert raw.startswith(b"event: error\n")
        [event] = _events(raw)
        assert event["type"] == "error"
        assert body.decode("utf-8", "replace") not in json.dumps(event)


class TestContinuationFallbacks:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "outbound", [b"not json", json.dumps({"model": "claude-test", "messages": "hi"}).encode()]
    )
    async def test_unreadable_request_body_ends_the_turn_after_running_calls(
        self, outbound: bytes
    ) -> None:
        round_one = _sse([TEXT, SAVE], "tool_use")
        proxy = _proxy([], SAVE_RESULT)
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        flt.feed(round_one)
        response = proxy._parse_sse_to_response(round_one.decode(), "anthropic")

        events = await _drain(
            proxy._continue_memory_tool_stream(
                flt,
                response,
                url="https://api.anthropic.com/v1/messages",
                outbound_headers={"x-api-key": "sk-test"},
                outbound_bytes=outbound,
                memory_user_id="user-1",
                memory_request_ctx=None,
                server_memory_tool_names=MEMORY_TOOLS,
                stream_state={},
                request_id="test-mem",
            )
        )

        proxy.memory_handler.handle_memory_tool_calls.assert_awaited_once()
        assert proxy.http_client.send.await_count == 0
        assert events[0]["delta"]["stop_reason"] == "end_turn"

    @pytest.mark.asyncio
    async def test_round_limit_stops_continuing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        round_one = _sse([TEXT, SAVE], "tool_use")
        proxy = _proxy([], SAVE_RESULT)
        monkeypatch.setattr(type(proxy), "_MEMORY_CONTINUATION_MAX_ROUNDS", 0)
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        flt.feed(round_one)
        response = proxy._parse_sse_to_response(round_one.decode(), "anthropic")

        events = await _drain(_continue(proxy, flt, response))

        proxy.memory_handler.handle_memory_tool_calls.assert_awaited_once()
        assert proxy.http_client.send.await_count == 0
        assert events[0]["delta"]["stop_reason"] == "end_turn"

    @pytest.mark.asyncio
    async def test_failed_continuation_round_sends_an_error_event(self) -> None:
        round_one = _sse([TEXT, SAVE], "tool_use")
        proxy = _proxy([], SAVE_RESULT)
        failed = MagicMock()
        failed.status_code = 529
        envelope = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
        failed.aread = AsyncMock(return_value=json.dumps(envelope).encode())
        failed.aclose = AsyncMock()
        proxy.http_client.send = AsyncMock(return_value=failed)
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        flt.feed(round_one)
        response = proxy._parse_sse_to_response(round_one.decode(), "anthropic")

        events = await _drain(_continue(proxy, flt, response))

        assert proxy.http_client.send.await_count == 1
        assert events == [envelope]
        failed.aclose.assert_awaited()

    @pytest.mark.asyncio
    async def test_calls_are_not_run_without_a_memory_user(self) -> None:
        proxy = _proxy([], SAVE_RESULT)
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        flt.feed(_sse([TEXT, SAVE], "tool_use"))

        events = await _drain(
            proxy._continue_memory_tool_stream(
                flt,
                None,
                url="https://api.anthropic.com/v1/messages",
                outbound_headers={"x-api-key": "sk-test"},
                outbound_bytes=b"{}",
                memory_user_id=None,
                memory_request_ctx=None,
                server_memory_tool_names=MEMORY_TOOLS,
                stream_state={},
                request_id="test-mem",
            )
        )

        proxy.memory_handler.handle_memory_tool_calls.assert_not_awaited()
        assert events[0]["delta"]["stop_reason"] == "end_turn"

    @pytest.mark.asyncio
    async def test_round_without_usage_still_continues(self) -> None:
        round_one = _sse([TEXT, SAVE], "tool_use")
        proxy = _proxy([_sse([{"type": "text", "text": "Saved."}], "end_turn")], SAVE_RESULT)
        flt = MemoryToolStreamFilter(MEMORY_TOOLS)
        flt.feed(round_one)
        response = proxy._parse_sse_to_response(round_one.decode(), "anthropic")
        response.pop("usage", None)

        events = await _drain(_continue(proxy, flt, response))

        assert proxy.http_client.send.await_count == 1
        texts = [e["delta"]["text"] for e in events if e["type"] == "content_block_delta"]
        assert texts == ["Saved."]
        assert events[-2]["delta"]["stop_reason"] == "end_turn"


class TestStreamingMemoryFallbacks:
    @pytest.mark.asyncio
    async def test_memory_calls_the_proxy_did_not_inject_are_left_to_the_client(self) -> None:
        raw = _sse([TEXT, SAVE], "tool_use")
        proxy = _proxy([raw], SAVE_RESULT)
        proxy.memory_handler.has_memory_tool_calls = MagicMock(return_value=True)
        events = await _client_view(proxy)

        assert events == _events(raw)
        proxy.memory_handler.handle_memory_tool_calls.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("server_tools", [MEMORY_TOOLS, frozenset()])
    async def test_subscription_credential_error_ends_the_message(
        self, server_tools: frozenset[str]
    ) -> None:
        refusal = {
            "type": "text",
            "text": "This credential is only authorized for use with Claude Code.",
        }
        proxy = _proxy([_sse([refusal], "end_turn")], SAVE_RESULT)
        events = await _client_view(proxy, server_memory_tool_names=server_tools)

        assert proxy.http_client.send.await_count == 1
        proxy.memory_handler.handle_memory_tool_calls.assert_not_awaited()
        assert [e["type"] for e in events][-2:] == ["message_delta", "message_stop"]

    @pytest.mark.asyncio
    async def test_buffer_cap_still_runs_withheld_calls(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import headroom.proxy.helpers as helpers

        proxy = _proxy([_sse([TEXT, SAVE], "tool_use")], SAVE_RESULT)
        monkeypatch.setattr(helpers, "MAX_SSE_BUFFER_SIZE", 64)
        events = await _client_view(proxy, server_memory_tool_names=MEMORY_TOOLS)

        assert not any(e.get("content_block", {}).get("type") == "tool_use" for e in events)
        proxy.memory_handler.handle_memory_tool_calls.assert_awaited_once()
        assert proxy.http_client.send.await_count == 1
        deltas = [e for e in events if e["type"] == "message_delta"]
        assert deltas[-1]["delta"]["stop_reason"] == "end_turn"


class TestServerMemoryToolNames:
    def test_injected_memory_tools_are_server_side(self) -> None:
        from headroom.proxy.memory_handler import server_memory_tool_names

        tools = [
            {"name": "Bash"},
            {"name": "memory_save"},
            {"name": "memory_search"},
            {"type": "memory_20250818", "name": "memory"},
            {"type": "web_search"},
            "not-a-tool",
        ]
        names = server_memory_tool_names(tools, [{"name": "Bash"}])
        assert names == frozenset({"memory_save", "memory_search", "memory"})

    def test_client_declared_memory_tool_stays_with_the_client(self) -> None:
        from headroom.proxy.memory_handler import server_memory_tool_names

        tools = [{"name": "memory_save"}, {"name": "memory_search"}]
        names = server_memory_tool_names(tools, [{"name": "memory_save"}, "junk"])
        assert names == frozenset({"memory_search"})
        assert server_memory_tool_names(None, None) == frozenset()


class TestHandlerPassesServerMemoryTools:
    def test_injected_memory_tools_reach_the_stream(self) -> None:
        from types import SimpleNamespace

        from fastapi.responses import StreamingResponse
        from fastapi.testclient import TestClient

        from headroom.proxy.server import ProxyConfig, create_app

        config = ProxyConfig(
            optimize=False,
            cache_enabled=False,
            rate_limit_enabled=False,
            cost_tracking_enabled=False,
            log_requests=False,
            ccr_inject_tool=False,
            ccr_handle_responses=False,
            ccr_context_tracking=False,
            image_optimize=False,
        )
        captured: dict[str, Any] = {}

        async def fake_stream_response(*args: Any, **kwargs: Any) -> StreamingResponse:
            captured.update(kwargs, body=args[2])

            async def gen() -> Any:
                yield b""

            return StreamingResponse(gen(), media_type="text/event-stream")

        memory_tools = [
            {"name": name, "description": name, "input_schema": {"type": "object"}}
            for name in sorted(MEMORY_TOOLS)
        ]
        with TestClient(create_app(config)) as client:
            proxy = client.app.state.proxy
            proxy.memory_handler = SimpleNamespace(
                config=SimpleNamespace(inject_context=False, inject_tools=True),
                is_project_unresolved=lambda _ctx: False,
                compute_memory_tool_definitions=lambda provider: memory_tools,
                get_beta_headers=lambda: {},
                has_memory_tool_calls=lambda resp, provider: False,
            )
            proxy._stream_response = fake_stream_response
            client.post(
                "/v1/messages",
                headers={
                    "x-api-key": "test-key",
                    "anthropic-version": "2023-06-01",
                    "x-headroom-user-id": "u1",
                },
                json={
                    "model": "claude-sonnet-4-6",
                    "max_tokens": 64,
                    "stream": True,
                    "tools": [{"name": "Bash", "input_schema": {"type": "object"}}],
                    "messages": [{"role": "user", "content": "remember the deploy region"}],
                },
            )

        assert captured["server_memory_tool_names"] == MEMORY_TOOLS
        assert MEMORY_TOOLS <= {t["name"] for t in captured["body"]["tools"]}

    @pytest.mark.parametrize("after_buffered_turn", [False, True])
    def test_streamed_openai_chat_gets_no_memory_tools(self, after_buffered_turn: bool) -> None:
        from types import SimpleNamespace

        from fastapi.responses import StreamingResponse
        from fastapi.testclient import TestClient

        from headroom.proxy.server import ProxyConfig, create_app

        config = ProxyConfig(
            optimize=False,
            cache_enabled=False,
            rate_limit_enabled=False,
            cost_tracking_enabled=False,
            log_requests=False,
            ccr_inject_tool=False,
            ccr_handle_responses=False,
            ccr_context_tracking=False,
            image_optimize=False,
        )
        captured: dict[str, Any] = {}

        async def fake_stream_response(url: str, headers: Any, body: Any, *a: Any, **kw: Any):
            captured["body"] = body

            async def gen() -> Any:
                yield b""

            return StreamingResponse(gen(), media_type="text/event-stream")

        memory_tools = [
            {
                "type": "function",
                "function": {"name": name, "description": name, "parameters": {}},
            }
            for name in sorted(MEMORY_TOOLS)
        ]
        from headroom.proxy.helpers import (
            _reset_session_tool_tracker_for_test,
            apply_session_sticky_memory_tools,
        )

        _reset_session_tool_tracker_for_test()
        with TestClient(create_app(config)) as client:
            proxy = client.app.state.proxy
            proxy.memory_handler = SimpleNamespace(
                config=SimpleNamespace(inject_context=False, inject_tools=True),
                compute_memory_tool_definitions=lambda provider: memory_tools,
                get_beta_headers=lambda: {},
                has_memory_tool_calls=lambda resp, provider: False,
            )
            proxy._stream_response = fake_stream_response
            proxy.session_tracker_store.compute_session_id = lambda *a, **k: "sess-mixed"
            if after_buffered_turn:
                # A buffered turn records the golden memory tools for the session.
                apply_session_sticky_memory_tools(
                    provider="openai",
                    session_id="sess-mixed",
                    request_id="r0",
                    existing_tools=[],
                    memory_tools_to_inject=memory_tools,
                    inject_this_turn=True,
                )
            client.post(
                "/v1/chat/completions",
                headers={"authorization": "Bearer sk-test", "x-headroom-user-id": "u1"},
                json={
                    "model": "gpt-4o-mini",
                    "stream": True,
                    "tools": [{"type": "function", "function": {"name": "Bash", "parameters": {}}}],
                    "messages": [{"role": "user", "content": "remember the deploy region"}],
                },
            )

        _reset_session_tool_tracker_for_test()
        names = {t["function"]["name"] for t in captured["body"]["tools"]}
        assert names == {"Bash"}


class TestStreamingRetainedByteLimit:
    SECRET = "s3cr3t-" * 256

    def _oversized_save(self) -> bytes:
        save = {**SAVE, "input": {"content": self.SECRET}}
        return _sse([TEXT, save], "tool_use")

    @pytest.mark.asyncio
    async def test_overflow_ends_the_stream_with_an_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import headroom.proxy.memory_tool_stream as mts

        monkeypatch.setattr(mts, "DEFAULT_MAX_RETAINED_BYTES", 256)
        proxy = _proxy([self._oversized_save()], SAVE_RESULT)
        events = await _client_view(proxy, server_memory_tool_names=MEMORY_TOOLS)

        assert events[-1]["type"] == "error"
        assert self.SECRET not in json.dumps(events)
        proxy.memory_handler.handle_memory_tool_calls.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_continuation_overflow_ends_the_stream_with_an_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import headroom.proxy.memory_tool_stream as mts

        monkeypatch.setattr(mts, "DEFAULT_MAX_RETAINED_BYTES", 1024)
        proxy = _proxy([_sse([TEXT, SAVE], "tool_use"), self._oversized_save()], SAVE_RESULT)
        events = await _client_view(proxy, server_memory_tool_names=MEMORY_TOOLS)

        assert proxy.http_client.send.await_count == 2
        proxy.memory_handler.handle_memory_tool_calls.assert_awaited_once()
        assert events[-1]["type"] == "error"
        assert self.SECRET not in json.dumps(events)


def _handler(tmp_path: Any) -> Any:
    from headroom.proxy.memory_handler import MemoryConfig, MemoryHandler

    return MemoryHandler(MemoryConfig(db_path=str(tmp_path / "memory.db")))


@pytest.mark.asyncio
async def test_overview_backend_failure_reaches_the_receipt_as_error(tmp_path: Any) -> None:
    """`view /memories` itself failing must not read as an empty store.

    The overview helper answers with help text even when its backend query
    raises, so the receipt said ``memory view ok`` -- identical to the control
    where the store is simply empty -- and the exception stayed invisible to the
    client. This runs the real dispatch, not the helper.
    """
    handler = _handler(tmp_path)
    backend = MagicMock()
    backend.search_memories = AsyncMock(side_effect=RuntimeError("internal-backend-marker"))
    handler._ensure_initialized = AsyncMock()  # type: ignore[method-assign]
    handler._resolve_for_request = lambda user_id, ctx: (backend, "user", user_id)  # type: ignore[method-assign]

    content = await handler._execute_native_memory_tool(
        {"command": "view", "path": "/memories/"}, "user-1"
    )

    assert "internal-backend-marker" not in content
    receipt = format_receipt([NATIVE_VIEW], [_native_result(content)])
    assert receipt == "[headroom memory] memory view error"


@pytest.mark.asyncio
async def test_empty_overview_receipt_still_reads_ok(tmp_path: Any) -> None:
    """The control for the failure case: an empty store is not an error."""
    handler = _handler(tmp_path)
    backend = MagicMock()
    backend.search_memories = AsyncMock(return_value=[])
    handler._ensure_initialized = AsyncMock()  # type: ignore[method-assign]
    handler._resolve_for_request = lambda user_id, ctx: (backend, "user", user_id)  # type: ignore[method-assign]

    content = await handler._execute_native_memory_tool(
        {"command": "view", "path": "/memories/"}, "user-1"
    )

    receipt = format_receipt([NATIVE_VIEW], [_native_result(content)])
    assert receipt == "[headroom memory] memory view ok"


def _receipt_block_indices(raw: bytes) -> set[int]:
    indices: set[int] = set()
    for frame in raw.split(b"\n\n"):
        data = frame.partition(b"data: ")[2]
        if b"[headroom memory]" not in data:
            continue
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            continue
        index = payload.get("index")
        if isinstance(index, int):
            indices.add(index)
    return indices


def _drop_blocks(raw: bytes, indices: set[int]) -> bytes:
    kept: list[bytes] = []
    for frame in raw.split(b"\n\n"):
        data = frame.partition(b"data: ")[2]
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            kept.append(frame)
            continue
        if payload.get("index") in indices:
            continue
        kept.append(frame)
    return b"\n\n".join(kept)


@pytest.mark.asyncio
async def test_receipts_off_is_byte_identical_to_a_stream_without_the_receipt() -> None:
    """The whole SSE byte stream, not just the extracted texts.

    Receipts off must add nothing: dropping the receipt block from the
    receipts-on stream has to reproduce the receipts-off stream byte for byte,
    so no stray delta, stop or stop_reason rewrite depends on the receipt.
    """
    script = [
        _sse([TEXT, SAVE], "tool_use"),
        _sse([{"type": "text", "text": "Saved."}], "end_turn"),
    ]
    off_proxy = _proxy(script, SAVE_RESULT)
    off_proxy._config.memory_tool_receipts = "off"
    off_raw = await _client_raw(off_proxy, server_memory_tool_names=MEMORY_TOOLS)

    on_proxy = _proxy(script, SAVE_RESULT)
    on_proxy._config.memory_tool_receipts = "text"
    on_raw = await _client_raw(on_proxy, server_memory_tool_names=MEMORY_TOOLS)

    assert b"[headroom memory]" not in off_raw
    receipt_indices = _receipt_block_indices(on_raw)
    assert receipt_indices, "the receipts-on stream carried no receipt block"
    assert _drop_blocks(on_raw, receipt_indices) == off_raw
