"""Beacon image telemetry: which images a request added, described without content."""

from __future__ import annotations

import base64
import io
import json
import textwrap
from typing import Any

import pytest

from headroom.telemetry import images as I
from headroom.telemetry import session as S

# A 1x1 PNG, as bytes in the request, so the tests that need no other format
# need no Pillow (it is an optional extra).
PNG_1X1 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="


def b64_image(fmt: str, size: tuple[int, int]) -> str:
    image = pytest.importorskip("PIL.Image")
    buf = io.BytesIO()
    image.new("RGB", size, (200, 30, 30)).save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


def anthropic_image(data: str) -> dict[str, Any]:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


class Outcome:
    request_id = "req-1"
    perf_request_id: str | None = None
    provider = "anthropic"
    model = "claude-sonnet-4-5"
    original_tokens = 1000
    tokens_saved = 0
    status_code = 200
    tags: dict[str, Any] = {}


def emit(*outcomes: Any) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    agg = S.SessionAggregator(rows.append)
    for index, outcome in enumerate(outcomes):
        agg.record(outcome, now=1000.0 + index)
    agg.flush_all()
    return rows[-1]


@pytest.fixture(autouse=True)
def beacon_on(monkeypatch):
    monkeypatch.setenv("HEADROOM_BEACON", "on")
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
    S._staged_images.clear()
    yield
    S._staged_images.clear()


@pytest.mark.parametrize(
    ("fmt", "media"), [("PNG", "png"), ("JPEG", "jpeg"), ("GIF", "gif"), ("WEBP", "webp")]
)
def test_dimensions_come_from_the_header(fmt, media):
    data = b64_image(fmt, (1200, 700))
    (fact,) = I.scan_request([{"role": "user", "content": [anthropic_image(data)]}])
    assert (fact.media, fact.width, fact.height) == (media, 1200, 700)
    assert fact.nbytes == len(base64.b64decode(data))


def test_line_wrapped_base64_keeps_its_size_and_dimensions():
    data = b64_image("JPEG", (640, 480))
    wrapped = "\n".join(textwrap.wrap(data, 76))
    (fact,) = I.scan_request([{"role": "user", "content": [anthropic_image(wrapped)]}])
    assert (fact.width, fact.height) == (640, 480)
    assert fact.nbytes == len(base64.b64decode(data))


def test_every_request_shape_is_recognised():
    facts = I.scan_request(
        [
            {  # Anthropic: a screenshot returned by a tool, and a URL image
                "role": "user",
                "content": [
                    {"type": "tool_result", "content": [anthropic_image(PNG_1X1)]},
                    {"type": "image", "source": {"type": "url", "url": "https://x.test/a.png"}},
                ],
            },
            {  # OpenAI Chat
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG_1X1}"}}
                ],
            },
            {"role": "tool", "content": [{"type": "image_url", "image_url": {"url": "https://x"}}]},
            # OpenAI Responses: an uploaded file, and a computer-use screenshot
            {"role": "user", "content": [{"type": "input_image", "file_id": "file-1"}]},
            {
                "type": "computer_call_output",
                "output": {
                    "type": "computer_screenshot",
                    "image_url": f"data:image/png;base64,{PNG_1X1}",
                },
            },
            # Gemini: inline, and inside a function response
            {"role": "user", "parts": [{"inlineData": {"mimeType": "image/gif", "data": "R0lG"}}]},
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "name": "screenshot",
                            "parts": [{"inlineData": {"mimeType": "image/png", "data": PNG_1X1}}],
                        }
                    }
                ],
            },
        ]
    )
    assert [(f.media, f.source, f.origin) for f in facts] == [
        ("png", "base64", "tool_result"),
        ("other", "url", "message"),
        ("png", "base64", "message"),
        ("other", "url", "tool_result"),
        ("other", "file", "message"),
        ("png", "base64", "tool_result"),
        ("gif", "base64", "message"),  # too short to sniff: the declared type
        ("png", "base64", "tool_result"),
    ]


def test_gemini_documents_and_audio_are_not_images():
    facts = I.scan_request(
        [
            {
                "role": "user",
                "parts": [
                    {"fileData": {"mimeType": "application/pdf", "fileUri": "gs://b/contract"}},
                    {"inlineData": {"mimeType": "application/pdf", "data": "JVBERi0x"}},
                    {"inline_data": {"mime_type": "audio/wav", "data": "UklGRg=="}},
                    {"inlineData": {"mimeType": "image/png", "data": PNG_1X1}},
                    {"fileData": {"fileUri": "gs://b/unlabelled"}},
                ],
            }
        ]
    )
    assert [(f.media, f.source) for f in facts] == [("png", "base64"), ("other", "file")]


def test_only_the_images_this_turn_added_are_counted():
    history = [
        {"role": "user", "content": [anthropic_image(PNG_1X1)]},
        {"role": "assistant", "content": "seen it"},
        {"role": "user", "content": "and now?"},
    ]
    assert I.scan_request(history) == ()
    # A trailing assistant message is a prefill, not a completed turn: the
    # image before it is this turn's, and history before that still is not.
    prefill = {"role": "assistant", "content": "{"}
    (fact,) = I.scan_request([{"role": "user", "content": [anthropic_image(PNG_1X1)]}, prefill])
    assert fact.media == "png"
    assert I.scan_request([*history, prefill]) == ()
    # A Responses tool call ends the assistant's part of the turn too.
    responses = [
        {"role": "user", "content": [{"type": "input_image", "file_id": "f1"}]},
        {"type": "computer_call", "action": {"type": "screenshot"}},
        {
            "type": "computer_call_output",
            "output": {"type": "computer_screenshot", "file_id": "f2"},
        },
    ]
    (fact,) = I.scan_request(responses)
    assert (fact.source, fact.origin) == ("file", "tool_result")


def test_hostile_bodies_count_nothing_and_never_raise():
    for body in (None, "text", [None, 3, "x"], [{"content": [{"type": "image", "source": "x"}]}]):
        S.record_images(body, "req-1")
    deep: Any = {"type": "image_url", "image_url": {"url": "data:image/png;base64,!!!!"}}
    for _ in range(50):
        deep = {"content": [deep]}
    S.record_images([deep], "req-1")
    payload = emit(Outcome())
    assert payload["images"]["new"] == 1  # the malformed "image" block, unsized
    assert payload["images"]["by_kind"][0]["media"] == "other"


def test_session_payload_reports_facts_and_never_the_image():
    png = b64_image("PNG", (2000, 1000))
    two = [{"role": "user", "content": [anthropic_image(png), anthropic_image(png)]}]
    S.record_images(two, "req-1")
    S.record_images([{"role": "user", "content": "no image"}], "req-1")
    S.record_image_compression("resize", "req-1")
    payload = emit(Outcome())

    images = payload["images"]
    assert (images["requests"], images["new"], images["max_per_request"]) == (1, 2, 2)
    nbytes = len(base64.b64decode(png))
    assert images["by_kind"] == [
        {"media": "png", "source": "base64", "origin": "message", "n": 2, "bytes": 2 * nbytes}
    ]
    side = images["hist"]["long_side_px"]
    assert sum(side["counts"]) == 2
    assert side["counts"][S._bucket(tuple(side["edges"]), 2000)] == 2
    assert images["compression"] == [{"technique": "resize", "n": 1}]
    assert png[:64] not in json.dumps(payload)


def test_the_images_section_has_one_shape_with_or_without_images():
    empty = emit(Outcome())["images"]
    assert empty["by_kind"] == [] and empty["compression"] == []
    assert set(empty) == {"requests", "new", "max_per_request", "by_kind", "hist", "compression"}


def test_nothing_is_staged_when_the_beacon_is_off(monkeypatch):
    monkeypatch.setenv("HEADROOM_BEACON", "off")
    S.record_images([{"role": "user", "content": [{"type": "input_image", "file_id": "f"}]}], "r")
    S.record_image_compression("ocr", "r")
    assert S._staged_images == {}


def image_turn() -> list[dict[str, Any]]:
    return [{"role": "user", "content": [anthropic_image(PNG_1X1)]}]


def test_images_count_only_in_their_own_requests_outcome():
    """A request rejected before it has an outcome must not lend its images
    to whichever turn folds next."""
    S.record_images(image_turn(), "rejected-1")
    S.record_images(image_turn(), "rejected-2")
    assert emit(Outcome())["images"]["new"] == 0  # req-1 sent no image

    S.record_images(image_turn(), "req-1")
    assert emit(Outcome())["images"]["new"] == 1


def test_a_websocket_turn_claims_its_connections_images():
    S.record_images(image_turn(), "ws-conn")
    turn = type("Turn", (Outcome,), {"request_id": "turn-7", "perf_request_id": "ws-conn"})()
    assert emit(turn)["images"]["new"] == 1


def test_unclaimed_requests_are_bounded():
    for index in range(S.MAX_PENDING_IMAGE_REQUESTS + 10):
        S.record_images(image_turn(), f"orphan-{index}")
    assert len(S._staged_images) == S.MAX_PENDING_IMAGE_REQUESTS
    assert "orphan-0" not in S._staged_images  # the oldest went first


@pytest.mark.parametrize("route", ["anthropic", "openai"])
def test_a_proxied_request_is_counted_even_with_image_compression_off(route, monkeypatch):
    """Through the real handlers: the count must not depend on the image stage."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from headroom.proxy.server import create_app
    from tests.test_compressor_selection_image_stage import (
        _anthropic_image_request,
        _config,
        _fake_retry,
        _openai_image_request,
    )

    rows: list[dict[str, Any]] = []
    agg = S.SessionAggregator(rows.append)
    monkeypatch.setattr(S, "record_outcome", agg.record)
    send = _anthropic_image_request if route == "anthropic" else _openai_image_request
    with TestClient(create_app(_config("token", None, image_optimize=False))) as client:
        client.app.state.proxy._retry_request = _fake_retry
        assert send(client).status_code == 200
    agg.flush_all()

    images = rows[-1]["images"]
    assert (images["requests"], images["new"]) == (1, 1)
    assert [(r["media"], r["source"], r["origin"]) for r in images["by_kind"]] == [
        ("png", "base64", "message")
    ]
    assert images["hist"]["long_side_px"]["counts"][0] == 1  # the 1x1 PNG


def test_locally_rejected_image_requests_are_not_counted(monkeypatch):
    """Two image requests refused by the budget check, then a text-only one
    that succeeds: the session has one turn and no images."""
    from unittest.mock import MagicMock

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from headroom.proxy.server import create_app
    from tests.test_compressor_selection_image_stage import (
        _config,
        _fake_retry,
        _openai_image_request,
    )

    rows: list[dict[str, Any]] = []
    agg = S.SessionAggregator(rows.append)
    monkeypatch.setattr(S, "record_outcome", agg.record)
    with TestClient(create_app(_config("token", None))) as client:
        proxy = client.app.state.proxy
        proxy._retry_request = _fake_retry
        real = proxy.cost_tracker
        gate = MagicMock(wraps=real) if real is not None else MagicMock()
        gate.check_budget.side_effect = [(False, 0.0), (False, 0.0), (True, None)]
        gate.budget_denial_detail.return_value = "budget exceeded"
        proxy.cost_tracker = gate
        assert _openai_image_request(client).status_code == 429
        assert _openai_image_request(client).status_code == 429
        proxy.cost_tracker = real
        text_only = client.post(
            "/v1/chat/completions",
            headers={"authorization": "Bearer test-key"},
            json={"model": "gpt-test", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert text_only.status_code == 200
    agg.flush_all()

    session = rows[-1]
    assert session["session"]["turns"] == 1
    assert session["images"]["requests"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("terminal", "counted"),
    [("response.failed", 0), ("response.incomplete", 0), ("response.completed", 1)],
)
async def test_a_failed_websocket_turns_images_do_not_reach_the_next_turn(
    monkeypatch, terminal, counted
):
    """On one Responses WebSocket: an image turn that ends with `terminal`,
    then a text-only turn that succeeds. The text turn added no image, so the
    image counts only if its own turn completed."""
    from tests.test_openai_codex_ws_lifecycle import _USAGE, _run_gated_ws_session

    def create(content: Any) -> str:
        frame = {"model": "gpt-5.4", "input": [{"role": "user", "content": content}]}
        return json.dumps({"type": "response.create", "response": frame})

    image = {"type": "input_image", "image_url": f"data:image/png;base64,{PNG_1X1}"}
    outcomes = await _run_gated_ws_session(
        monkeypatch,
        [(_USAGE, [], 0), (_USAGE, [], 0)],
        terminal_types={0: terminal},
        frames=[create([image]), create("describe it")],
    )

    assert outcomes
    images = emit(*outcomes)["images"]
    assert (images["requests"], images["new"]) == (counted, counted)
    assert S._staged_images == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", ["response.failed", "response.incomplete", "error"])
async def test_overlapping_websocket_creates_settle_the_turn_that_ended(monkeypatch, terminal):
    """On one Responses WebSocket: a text-only create, then an image create
    sent before the first response ends. The first ends with `terminal`
    (`error`: rejected before it started), the second completes with usage,
    so the image turn contributes one image."""
    from tests.test_openai_codex_ws_lifecycle import _USAGE, _run_gated_ws_session

    def create(content: Any) -> str:
        frame = {"model": "gpt-5.4", "input": [{"role": "user", "content": content}]}
        return json.dumps({"type": "response.create", "response": frame})

    image = {"type": "input_image", "image_url": f"data:image/png;base64,{PNG_1X1}"}
    outcomes = await _run_gated_ws_session(
        monkeypatch,
        [(_USAGE, [], 0), (_USAGE, [], 0)],
        terminal_types={0: terminal},
        frames=[create("hello"), create([image])],
        overlap=True,
    )

    assert outcomes
    images = emit(*outcomes)["images"]
    assert (images["requests"], images["new"]) == (1, 1)
    assert S._staged_images == {}


def _ws_create(content: Any, lane: str | None) -> str:
    frame: dict[str, Any] = {"model": "gpt-5.4", "input": [{"role": "user", "content": content}]}
    if lane is not None:
        frame["stream_id"] = lane
    return json.dumps({"type": "response.create", "response": frame})


def _ws_event(
    kind: str, rid: str | None, lane: str | None, code: str = "previous_response_not_found"
) -> str:
    """A server event; named lanes carry their stream_id, the default lane none."""
    event: dict[str, Any] = {"type": kind}
    if lane is not None:
        event["stream_id"] = lane
    if kind == "error":
        event["error"] = {"code": code}
    else:
        response: dict[str, Any] = {"id": rid} if rid else {}
        if kind == "response.completed":
            response["usage"] = {"input_tokens": 100, "output_tokens": 10}
        event["response"] = response
    return json.dumps(event)


# Turns: (has image, lane). Script: (turn index, event kind); `-` on a lane
# drops it from the event (a terminal that names only its response id).
# `invalid` is upstream refusing a create's stream_id: an `invalid_stream_id`
# error that, as documented, names no stream_id.
_LANE_CASES = {
    # The reviewer's case: text on one named stream, image on another; the
    # image completes, then the text fails.
    "named-text-fails-after-image": (
        [(False, "planner"), (True, "research")],
        [(0, "created"), (1, "created"), (1, "completed"), (0, "failed")],
        (1, 1),
    ),
    "named-text-incomplete-after-image": (
        [(False, "planner"), (True, "research")],
        [(0, "created"), (1, "created"), (1, "completed"), (0, "incomplete")],
        (1, 1),
    ),
    "default-text-fails-after-named-image": (
        [(False, None), (True, "research")],
        [(0, "created"), (1, "created"), (1, "completed"), (0, "failed")],
        (1, 1),
    ),
    "named-text-fails-after-default-image": (
        [(False, "planner"), (True, None)],
        [(0, "created"), (1, "created"), (1, "completed"), (0, "failed")],
        (1, 1),
    ),
    "named-image-fails-after-text-completes": (
        [(True, "planner"), (False, "research")],
        [(0, "created"), (1, "created"), (1, "completed"), (0, "failed")],
        (0, 0),
    ),
    "same-named-lane-runs-in-order": (
        [(False, "main"), (True, "main")],
        [(0, "created"), (0, "failed"), (1, "created"), (1, "completed")],
        (1, 1),
    ),
    "named-text-rejected-image-completes": (
        [(False, "planner"), (True, "research")],
        [(1, "created"), (0, "error"), (1, "completed")],
        (1, 1),
    ),
    "named-image-rejected-text-completes": (
        [(True, "planner"), (False, "research")],
        [(1, "created"), (0, "error"), (1, "completed")],
        (0, 0),
    ),
    "terminals-without-stream-id-bind-by-response-id": (
        [(False, "planner"), (True, "research")],
        [(0, "created"), (1, "created"), (1, "completed-"), (0, "failed-")],
        (1, 1),
    ),
    # The reviewer's case: an image create on the default lane is still
    # waiting when a create on an invalid lane is refused; the default turn
    # then completes and keeps its image.
    "invalid-lane-refused-default-image-completes": (
        [(True, None), (False, "invalid lane")],
        [(1, "invalid"), (0, "created"), (0, "completed")],
        (1, 1),
    ),
    "invalid-lane-image-refused-default-text-completes": (
        [(False, None), (True, "invalid lane")],
        [(1, "invalid"), (0, "created"), (0, "completed")],
        (0, 0),
    ),
    "oldest-malformed-lane-is-the-refused-one": (
        [(True, "bad lane"), (False, "planner"), (True, None)],
        [(2, "created"), (1, "created"), (0, "invalid"), (2, "completed"), (1, "completed")],
        (1, 1),
    ),
    # A valid named create waiting longer than the malformed one is not the
    # one refused: age alone does not pick the lane.
    "valid-named-image-waits-while-malformed-lane-refused": (
        [(True, "planner"), (False, "invalid lane")],
        [(1, "invalid"), (0, "created"), (0, "completed")],
        (1, 1),
    ),
    # An empty stream_id is malformed, not the default lane: its create is
    # the refused one, and the default turn after it keeps its own count.
    "empty-stream-id-image-refused-default-text-completes": (
        [(True, ""), (False, None)],
        [(0, "invalid"), (1, "created"), (1, "completed")],
        (0, 0),
    ),
    "default-lane-rejection-still-drops-its-images": (
        [(True, None), (False, "research")],
        [(1, "created"), (0, "error"), (1, "completed")],
        (0, 0),
    ),
    "two-image-lanes-one-fails": (
        [(True, "planner"), (True, "research")],
        [(0, "created"), (1, "created"), (0, "failed"), (1, "completed")],
        (1, 1),
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize(("turns", "steps", "expected"), _LANE_CASES.values(), ids=_LANE_CASES)
async def test_websocket_image_tallies_settle_per_stream(monkeypatch, turns, steps, expected):
    """Creates on several stream_id lanes of one Responses WebSocket, all sent
    before any response ends; events interleave across lanes. Each terminal
    event settles the turn whose response it ends, so only completed image
    turns count."""
    from tests.test_openai_codex_ws_lifecycle import _USAGE, _run_gated_ws_session

    image = {"type": "input_image", "image_url": f"data:image/png;base64,{PNG_1X1}"}
    events = []
    for turn, kind in steps:
        lane = turns[turn][1]
        if kind.endswith("-"):
            kind, lane = kind[:-1], None
        if kind == "invalid":
            events.append(_ws_event("error", None, None, code="invalid_stream_id"))
            continue
        if kind != "error":
            kind = f"response.{kind}"
        events.append(_ws_event(kind, f"r_{turn}" if kind != "error" else None, lane))
    outcomes = await _run_gated_ws_session(
        monkeypatch,
        [(_USAGE, [], 0) for _ in turns],
        frames=[_ws_create([image] if has else "hello", lane) for has, lane in turns],
        overlap=True,
        script=[(len(turns), events)],
    )

    assert outcomes
    images = emit(*outcomes)["images"]
    assert (images["requests"], images["new"]) == expected
    assert S._staged_images == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("lane", [None, "main"])
@pytest.mark.parametrize("next_terminal", ["response.failed", "response.completed"])
async def test_websocket_memory_continuation_settles_its_own_turn(monkeypatch, lane, next_terminal):
    """An image turn answered through a hidden memory-tool call and its
    continuation, then a text-only turn on the same lane: the image counts
    once, whatever the text turn's ending."""
    from tests.test_openai_codex_ws_lifecycle import _USAGE, _run_gated_ws_session

    image = {"type": "input_image", "image_url": f"data:image/png;base64,{PNG_1X1}"}
    call = {
        "type": "function_call",
        "id": "fc-1",
        "call_id": "call-1",
        "name": "memory_search",
        "arguments": "{}",
    }

    def item(kind: str) -> str:
        event: dict[str, Any] = {"type": kind, "item": call}
        if lane is not None:
            event["stream_id"] = lane
        return json.dumps(event)

    script = [
        (
            1,
            [
                _ws_event("response.created", "r_hidden", lane),
                item("response.output_item.added"),
                item("response.output_item.done"),
                _ws_event("response.completed", "r_hidden", lane),
            ],
        ),
        (
            2,
            [
                _ws_event("response.created", "r_cont", lane),
                _ws_event("response.completed", "r_cont", lane),
            ],
        ),
        (
            3,
            [
                _ws_event("response.created", "r_text", lane),
                _ws_event(next_terminal, "r_text", lane),
            ],
        ),
    ]
    outcomes = await _run_gated_ws_session(
        monkeypatch,
        [(_USAGE, [], 0), (_USAGE, [], 0)],
        frames=[_ws_create([image], lane), _ws_create("thanks", lane)],
        script=script,
        memory=True,
    )

    assert outcomes
    images = emit(*outcomes)["images"]
    assert (images["requests"], images["new"]) == (1, 1)
    assert S._staged_images == {}
