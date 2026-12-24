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

A carrier is there to be priced. It is not a turn of the conversation, so the router
gives it no place when it counts a position from the end, and leaves it out of a window
that is a share of the conversation.

The messages built here are the ones the SDK sends for the conversation each test names.
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from typing import Any

import pytest

import headroom.transforms.content_router as content_router_module
from headroom.tokenizers.base import BaseTokenizer
from headroom.transforms.content_detector import ContentType, DetectionResult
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


def _stub_router(
    monkeypatch: pytest.MonkeyPatch, config: ContentRouterConfig | None = None
) -> ContentRouter:
    """A router whose compressor returns one fixed string for any content.

    SMART_CRUSHER is a strategy the router accepts without a retrieval marker, so
    whatever reaches the compressor comes back as ``_STUB``.
    """
    router = ContentRouter(config or ContentRouterConfig())

    def compress(*_args: Any, **_kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(
            compressed=_STUB,
            compression_ratio=0.01,
            strategy_used=CompressionStrategy.SMART_CRUSHER,
        )

    monkeypatch.setattr(router, "compress", compress)
    return router


def _pin_source_code(monkeypatch: pytest.MonkeyPatch, source: str) -> None:
    """Classify ``source`` as source code whichever detector backend is in use.

    The recent-code guard acts on that classification, and the backends disagree on a
    JSON-escaped string that is one line. These tests are about the guard.
    """
    detect = content_router_module._detect_content

    def pinned(content: str) -> DetectionResult:
        if content == source:
            return DetectionResult(ContentType.SOURCE_CODE, 1.0, {"language": "python"})
        return detect(content)

    monkeypatch.setattr(content_router_module, "_detect_content", pinned)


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


def _call(call_id: str, tool: str) -> dict[str, Any]:
    """A model turn that calls ``tool``."""
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": tool, "arguments": '{"path":"report.json"}'},
                "_headroomGemini": {"call": {"id": call_id}},
            }
        ],
    }


def _response(
    call_id: str, tool: str, body: str, *, attachment_turn: int | None = None
) -> list[dict[str, Any]]:
    """The user turn that answers ``call_id`` with a functionResponse.

    With ``attachment_turn``, the turn's index in the Gemini conversation, the
    functionResponse also has an inline PNG in ``parts``: the SDK sends it in a carrier
    ahead of the response, which it then marks ``sameTurn``.
    """
    response: dict[str, Any] = {
        "role": "tool",
        "content": body,
        "tool_call_id": call_id,
        "_headroomGemini": {"call": {"id": call_id, "name": tool}},
    }
    if attachment_turn is None:
        return [response]
    response["_headroomGemini"]["sameTurn"] = True
    carrier = {
        "role": "tool",
        "content": [
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
                "_headroomGemini": {"media": {"displayName": "chart.png"}},
            }
        ],
        "tool_call_id": f"gemini_carried_{attachment_turn}",
        "_headroomGemini": {"carrier": [{"response": 0}]},
    }
    return [carrier, response]


def _tool_turn(tool: str, body: str, *, attachment: bool) -> list[dict[str, Any]]:
    """A question, a model call to ``tool``, and its functionResponse."""
    return [
        {"role": "user", "content": "Open the report."},
        _call("call_1", tool),
        *_response("call_1", tool, body, attachment_turn=2 if attachment else None),
    ]


def _source_then_chart(*, attachment: bool) -> list[dict[str, Any]]:
    """A fetch_source result, then a model call to render_chart, its response and a reply.

    The source result is the fourth message from the end. With ``attachment`` the chart
    response has a PNG, and its carrier sits between the source result and the end.
    """
    return [
        {"role": "user", "content": "Chart the handler latency."},
        _call("call_1", "fetch_source"),
        *_response("call_1", "fetch_source", _source()),
        _call("call_2", "render_chart"),
        *_response(
            "call_2", "render_chart", '{"ok":true}', attachment_turn=4 if attachment else None
        ),
        {"role": "assistant", "content": "Here is the chart."},
    ]


def _read_then_chart(*, later: int, attachment: bool) -> tuple[list[dict[str, Any]], int]:
    """Nine text turns, a request, a Read result and ``later`` messages; and the read's index.

    The later messages are a model call to render_chart, its response and the turns of a
    short exchange. With ``attachment`` the chart response has a PNG, and its carrier sits
    between the Read result and the end.
    """
    earlier = [
        {"role": "assistant" if i % 2 else "user", "content": f"Earlier turn {i}."}
        for i in range(9)
    ]
    closing = [
        {"role": "assistant", "content": "Here is the chart."},
        {"role": "user", "content": "Thanks."},
    ]
    messages = [
        *earlier,
        {"role": "user", "content": "Open the report."},
        _call("call_1", "Read"),
        *_response("call_1", "Read", _report()),
        _call("call_2", "render_chart"),
        *_response(
            "call_2", "render_chart", '{"ok":true}', attachment_turn=13 if attachment else None
        ),
        *closing[: later - 2],
    ]
    return messages, len(earlier) + 2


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
    _pin_source_code(monkeypatch, _source())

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
    _pin_source_code(monkeypatch, _source())

    result = _stub_router(monkeypatch).apply(copy.deepcopy([*turn, *later]), _get_tokenizer())

    assert result.messages[len(turn) - 1]["content"] == _STUB


@pytest.mark.parametrize("attachment", [False, True], ids=["alone", "with_png"])
def test_default_recent_window_reaches_an_earlier_result_past_a_carrier(
    monkeypatch: pytest.MonkeyPatch, attachment: bool
) -> None:
    """A later turn's attachment does not push an earlier result out of the window."""
    messages = _source_then_chart(attachment=attachment)
    _pin_source_code(monkeypatch, _source())

    result = _stub_router(monkeypatch).apply(copy.deepcopy(messages), _get_tokenizer())

    assert result.messages == messages
    assert "router:protected:recent_code" in result.transforms_applied


@pytest.mark.parametrize("attachment", [False, True], ids=["alone", "with_png"])
def test_default_recent_window_is_no_wider_for_a_carrier(
    monkeypatch: pytest.MonkeyPatch, attachment: bool
) -> None:
    """The control for the test above: a fifth message from the end is rewritten either way."""
    messages = [*_source_then_chart(attachment=attachment), {"role": "user", "content": "Thanks."}]
    _pin_source_code(monkeypatch, _source())

    result = _stub_router(monkeypatch).apply(copy.deepcopy(messages), _get_tokenizer())

    assert result.messages[2]["content"] == _STUB


@pytest.mark.parametrize("attachment", [False, True], ids=["alone", "with_png"])
def test_stated_recent_window_is_counted_the_same_way(
    monkeypatch: pytest.MonkeyPatch, attachment: bool
) -> None:
    """A window the caller states does not count the carrier either.

    ``protectRecent: 4`` over the last four Gemini turns reaches the SDK's proxy as
    ``protect_recent: 4`` with and without the PNG.
    """
    messages = _source_then_chart(attachment=attachment)
    _pin_source_code(monkeypatch, _source())
    router = _stub_router(monkeypatch)

    kept = router.apply(copy.deepcopy(messages), _get_tokenizer(), protect_recent=4)
    lost = router.apply(copy.deepcopy(messages), _get_tokenizer(), protect_recent=3)

    assert kept.messages == messages
    assert lost.messages[2]["content"] == _STUB


def _call_named_like_the_carrier() -> list[dict[str, Any]]:
    """A model call to a function named ``carried_4`` without an id, and its response.

    The SDK sends a call that has no id as ``gemini_<name>``: here the id of turn 4's carrier.
    """
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "gemini_carried_4",
                    "type": "function",
                    "function": {"name": "carried_4", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "content": '{"ok":true}',
            "tool_call_id": "gemini_carried_4",
            "_headroomGemini": {"call": {"name": "carried_4"}},
        },
    ]


def test_a_later_call_does_not_claim_a_carrier(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tool message answers a call made before it, so a carrier stays one.

    The carrier of the chart response is sent before the model makes the later call, under
    an id that call then takes. The source result is still the fifth turn from the end.
    """
    messages = [*_source_then_chart(attachment=True)[:-1], *_call_named_like_the_carrier()]
    _pin_source_code(monkeypatch, _source())
    router = _stub_router(monkeypatch)

    kept = router.apply(copy.deepcopy(messages), _get_tokenizer(), protect_recent=5)
    lost = router.apply(copy.deepcopy(messages), _get_tokenizer(), protect_recent=4)

    assert kept.messages == messages
    assert lost.messages[2]["content"] == _STUB


def test_a_block_message_under_the_id_of_an_earlier_call_takes_a_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The control for the test above, and why the SDK gives a carrier an id no call has.

    A tool message of blocks that answers a call is a tool's result: a turn of the
    conversation. Here the blocks come after the call whose id they are under, so the source
    result is the fifth from the end and the default window does not reach it.
    """
    question, fetch, source, _chart_call, carrier, _chart_response, reply = _source_then_chart(
        attachment=True
    )
    call, response = _call_named_like_the_carrier()
    messages = [question, fetch, source, call, carrier, response, reply]
    _pin_source_code(monkeypatch, _source())

    result = _stub_router(monkeypatch).apply(copy.deepcopy(messages), _get_tokenizer())

    assert result.messages[2]["content"] == _STUB


@pytest.mark.parametrize(
    "tool_call_id", [["x"], {"x": 1}, 7, None], ids=["a_list", "an_object", "a_number", "none"]
)
def test_a_block_message_under_an_id_that_is_no_string_is_left_alone(tool_call_id: Any) -> None:
    """A tool message can arrive under any id. Looking for carriers must not raise on one.

    An id that is no string answers no call, so the message is a carrier and is returned as
    it came, like any tool message of image blocks.
    """
    messages = [
        {"role": "user", "content": "Chart the handler latency."},
        _call("call_1", "render_chart"),
        {
            "role": "tool",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
            ],
            "tool_call_id": tool_call_id,
        },
        {"role": "assistant", "content": "Here is the chart."},
    ]

    result = ContentRouter(ContentRouterConfig()).apply(copy.deepcopy(messages), _get_tokenizer())

    assert result.messages == messages


@pytest.mark.parametrize("attachment", [False, True], ids=["alone", "with_png"])
def test_adaptive_read_window_is_no_wider_for_a_carrier(
    monkeypatch: pytest.MonkeyPatch, attachment: bool
) -> None:
    """A carrier does not enlarge the share of the conversation whose reads are protected.

    In token mode that share is the last 30%, and no less than four messages: four of 16.
    The Read result is the fifth from the end. A carrier makes 17 messages, of which 30%
    is five.
    """
    messages, read = _read_then_chart(later=4, attachment=attachment)
    router = _stub_router(monkeypatch, ContentRouterConfig(protect_recent_reads_fraction=0.3))

    result = router.apply(copy.deepcopy(messages), _get_tokenizer())

    assert result.messages[read]["content"] == _STUB


@pytest.mark.parametrize("attachment", [False, True], ids=["alone", "with_png"])
def test_adaptive_read_window_covers_a_read_at_its_edge(
    monkeypatch: pytest.MonkeyPatch, attachment: bool
) -> None:
    """The control for the test above: one message nearer the end the same read is kept."""
    messages, _ = _read_then_chart(later=3, attachment=attachment)
    router = _stub_router(monkeypatch, ContentRouterConfig(protect_recent_reads_fraction=0.3))

    result = router.apply(copy.deepcopy(messages), _get_tokenizer())

    assert result.messages == messages
    assert "router:excluded:tool" in result.transforms_applied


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
