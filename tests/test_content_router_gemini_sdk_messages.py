"""Regression tests: the messages the TypeScript SDK sends for a Gemini turn (#4817).

``geminiToOpenAI`` in ``sdk/typescript/src/utils/format.ts`` turns a Gemini conversation
into the messages ``/v1/compress`` reads. The router decides by message, so the SDK keeps
two shapes exactly as they were, and these tests pin the router side of that:

* A user turn's text is the plain string of one user message, whatever else the turn
  holds. ``_detect_analysis_intent`` reads only a string, so a server ``toolResponse`` in
  the same turn rides in the message's private key instead of making it a block list.
* A ``functionResponse`` is a tool message whose content is the response as a JSON
  string: the one path that applies the tool exclusions and the recent-code guard. Its
  attachments (``functionResponse.parts``, a tool's image output) travel in a carrier, a
  tool message of content blocks sent just ahead of it under an id no tool call has.

The messages built here are the ones the SDK sends for the conversation each test names.
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from typing import Any

import pytest

from headroom.tokenizers.base import BaseTokenizer
from headroom.transforms.content_router import (
    CompressionStrategy,
    ContentRouter,
    ContentRouterConfig,
)

_STUB = "[compressed]"


def _get_tokenizer() -> Any:
    from headroom.providers import OpenAIProvider
    from headroom.tokenizer import Tokenizer

    provider = OpenAIProvider()
    token_counter = provider.get_token_counter("gpt-4o")
    return Tokenizer(token_counter, "gpt-4o")


def _stub_router(monkeypatch: pytest.MonkeyPatch) -> ContentRouter:
    """A router whose compressor returns one fixed string for any content.

    SMART_CRUSHER is a strategy the router accepts without a retrieval marker, so
    whatever reaches the compressor comes back as ``_STUB``.
    """
    router = ContentRouter(ContentRouterConfig())

    def compress(*_args: Any, **_kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(
            compressed=_STUB,
            compression_ratio=0.01,
            strategy_used=CompressionStrategy.SMART_CRUSHER,
        )

    monkeypatch.setattr(router, "compress", compress)
    return router


def _report() -> str:
    """A long JSON tool output, serialized as ``JSON.stringify`` does."""
    rows = [
        {
            "id": i,
            "level": "WARN" if i % 7 == 0 else "INFO",
            "msg": f"request {i} served from pool {i % 5}",
        }
        for i in range(300)
    ]
    return json.dumps({"rows": rows}, separators=(",", ":"))


def _source() -> str:
    """Python source a tool returned as a bare string, serialized as ``JSON.stringify`` does."""
    code = "\n".join(
        f"def handler_{i}(request, pool):\n"
        "    conn = pool.acquire()\n"
        "    try:\n"
        f"        return conn.execute(request.query, timeout={i})\n"
        "    finally:\n"
        "        pool.release(conn)\n"
        for i in range(40)
    )
    return json.dumps(code)


def _tool_turn(tool: str, body: str, *, attachment: bool) -> list[dict[str, Any]]:
    """A question, a model call to ``tool``, and its functionResponse.

    With ``attachment`` the functionResponse also has an inline PNG in ``parts``: the SDK
    sends it as a carrier ahead of the response, which it then marks ``sameTurn``.
    """
    response: dict[str, Any] = {
        "role": "tool",
        "content": body,
        "tool_call_id": "call_1",
        "_headroomGemini": {"call": {"id": "call_1", "name": tool}},
    }
    carrier: list[dict[str, Any]] = []
    if attachment:
        response["_headroomGemini"]["sameTurn"] = True
        carrier = [
            {
                "role": "tool",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
                        "_headroomGemini": {"media": {"displayName": "chart.png"}},
                    }
                ],
                "tool_call_id": "gemini_carried_2",
                "_headroomGemini": {"carrier": [{"response": 0}]},
            }
        ]
    return [
        {"role": "user", "content": "Open the report."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": tool, "arguments": '{"path":"report.json"}'},
                    "_headroomGemini": {"call": {"id": "call_1"}},
                }
            ],
        },
        *carrier,
        response,
    ]


def test_analysis_intent_is_read_from_a_user_turn_that_holds_a_server_tool_response() -> None:
    # Gemini: the model calls read_file; the user turn holds the text "Review this code.",
    # a server toolResponse and the functionResponse.
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "gemini_read_file",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path":"app.py"}'},
                }
            ],
        },
        {
            "role": "user",
            "content": "Review this code.",
            "_headroomGemini": {
                "untranslated": [
                    {
                        "index": 1,
                        "part": {
                            "toolResponse": {"name": "google_search", "response": {"results": []}}
                        },
                    }
                ]
            },
        },
        {
            "role": "tool",
            "content": '{"source":"def f(): pass"}',
            "tool_call_id": "gemini_read_file",
            "_headroomGemini": {"call": {"name": "read_file"}, "sameTurn": True},
        },
    ]

    assert ContentRouter(ContentRouterConfig())._detect_analysis_intent(messages) is True


@pytest.mark.parametrize("attachment", [False, True], ids=["alone", "with_png"])
def test_protected_tool_output_stays_byte_identical(
    monkeypatch: pytest.MonkeyPatch, attachment: bool
) -> None:
    messages = _tool_turn("view", _report(), attachment=attachment)

    result = _stub_router(monkeypatch).apply(copy.deepcopy(messages), _get_tokenizer())

    assert result.messages == messages
    assert "router:excluded:tool" in result.transforms_applied


@pytest.mark.parametrize("attachment", [False, True], ids=["alone", "with_png"])
def test_unprotected_tool_output_is_compressed_and_all_else_returned(
    monkeypatch: pytest.MonkeyPatch, attachment: bool
) -> None:
    """The control for the test above: the stub does rewrite what the router hands it."""
    messages = _tool_turn("fetch_report", _report(), attachment=attachment)

    result = _stub_router(monkeypatch).apply(copy.deepcopy(messages), _get_tokenizer())

    # Only the body changed. The carrier and every private key came back as sent, which is
    # what lets the SDK put the turn together again.
    assert result.messages[-1] == {**messages[-1], "content": _STUB}
    assert result.messages[:-1] == messages[:-1]


@pytest.mark.parametrize("attachment", [False, True], ids=["alone", "with_png"])
def test_recent_code_guard_covers_a_response_at_the_edge_of_its_window(
    monkeypatch: pytest.MonkeyPatch, attachment: bool
) -> None:
    """The carrier is ahead of the response, so the response keeps its distance from the end."""
    later = [
        {"role": "assistant", "content": "Read it."},
        {"role": "user", "content": "Go on."},
        {"role": "assistant", "content": "One moment."},
    ]
    assert len(later) == ContentRouterConfig().protect_recent_code - 1
    messages = [*_tool_turn("fetch_source", _source(), attachment=attachment), *later]

    result = _stub_router(monkeypatch).apply(copy.deepcopy(messages), _get_tokenizer())

    assert result.messages == messages
    assert "router:protected:recent_code" in result.transforms_applied


def test_recent_code_guard_ends_one_message_past_its_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The control for the test above: one message further back the same body is rewritten."""
    later = [
        {"role": "assistant", "content": "Read it."},
        {"role": "user", "content": "Go on."},
        {"role": "assistant", "content": "One moment."},
        {"role": "user", "content": "And then?"},
    ]
    turn = _tool_turn("fetch_source", _source(), attachment=True)

    result = _stub_router(monkeypatch).apply(copy.deepcopy([*turn, *later]), _get_tokenizer())

    assert result.messages[len(turn) - 1]["content"] == _STUB


class _CharCounter(BaseTokenizer):
    """A deterministic counter: one token per character of text."""

    def count_text(self, text: str) -> int:
        return len(text)


def test_attachment_is_priced_as_an_image_not_as_base64_text() -> None:
    alone = _tool_turn("render_chart", '{"ok":true}', attachment=False)
    attached = _tool_turn("render_chart", '{"ok":true}', attachment=True)
    # A screenshot is megabytes of base64. Counted as text it would swamp the estimate.
    attached[2]["content"][0]["image_url"]["url"] = "data:image/png;base64," + "A" * 2_000_000

    counter = _CharCounter()
    added = counter.count_messages(attached) - counter.count_messages(alone)

    assert 1600 <= added < 1700
