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
    S._drain_staged_images()
    yield
    S._drain_staged_images()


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
        S.record_images(body)
    deep: Any = {"type": "image_url", "image_url": {"url": "data:image/png;base64,!!!!"}}
    for _ in range(50):
        deep = {"content": [deep]}
    S.record_images([deep])
    payload = emit(Outcome())
    assert payload["images"]["new"] == 1  # the malformed "image" block, unsized
    assert payload["images"]["by_kind"][0]["media"] == "other"


def test_session_payload_reports_facts_and_never_the_image():
    png = b64_image("PNG", (2000, 1000))
    S.record_images([{"role": "user", "content": [anthropic_image(png), anthropic_image(png)]}])
    S.record_images([{"role": "user", "content": "no image"}])
    S.record_image_compression("resize")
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
    S.record_images([{"role": "user", "content": [{"type": "input_image", "file_id": "f"}]}])
    S.record_image_compression("ocr")
    assert S._drain_staged_images().requests == 0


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

    staged: list[Any] = []
    monkeypatch.setattr(S, "record_outcome", lambda outcome: staged.append(outcome))
    send = _anthropic_image_request if route == "anthropic" else _openai_image_request
    with TestClient(create_app(_config("token", None, image_optimize=False))) as client:
        client.app.state.proxy._retry_request = _fake_retry
        assert send(client).status_code == 200

    tally = S._drain_staged_images()
    assert (tally.requests, tally.new) == (1, 1)
    assert list(tally.kinds) == [("png", "base64", "message")]
    assert tally.side_hist[0] == 1  # the 1x1 PNG
