"""Miss forensics through every Anthropic handler call site (#1309).

Two real requests per path go through ``create_app``: turn 1 leaves a cached
prefix (a cache write, no read), turn 2 continues the conversation with one
more tool and reads nothing. Each of the four sites that classifies a miss
(direct non-streaming, direct streaming, translating backend non-streaming
and streaming) must build the request's cache-key fingerprint and hand it to
the tracker, so ``/stats`` and the Prometheus counter name ``tools_added``
instead of the cold start this used to be.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from headroom.backends.base import BackendResponse, StreamEvent  # noqa: E402
from headroom.proxy.server import ProxyConfig, create_app  # noqa: E402

MODEL = "claude-haiku-4-5-20251001"
BACKEND_MODEL = "claude-3-5-sonnet-20241022"
SYSTEM = [{"type": "text", "text": "You are a data assistant. Be terse. " * 50}]
USAGE = {
    "input_tokens": 20,
    "output_tokens": 2,
    "cache_read_input_tokens": 0,
    "cache_creation_input_tokens": 3200,
}


def _tool(name: str, *, deferred: bool = False) -> dict[str, Any]:
    tool: dict[str, Any] = {
        "name": name,
        "description": f"{name} tool",
        "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
    }
    if deferred:
        tool["defer_loading"] = True
    return tool


TURN1 = [{"role": "user", "content": [{"type": "text", "text": "list the items"}]}]
TURN2 = TURN1 + [
    {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
    {"role": "user", "content": [{"type": "text", "text": "now summarize"}]},
]
TOOLS1 = [_tool("Read"), _tool("Edit")]


def _message(model: str) -> dict[str, Any]:
    return {
        "id": "msg_fake",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": dict(USAGE),
    }


def _sse_events(model: str) -> list[dict[str, Any]]:
    start = _message(model)
    start["content"] = []
    start["stop_reason"] = None
    return [
        {"type": "message_start", "message": start},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 2},
        },
        {"type": "message_stop"},
    ]


def _sse(event: dict[str, Any]) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"


def _config(**overrides: Any) -> ProxyConfig:
    settings: dict[str, Any] = {
        "optimize": False,
        "cache_enabled": False,
        "rate_limit_enabled": False,
        "cost_tracking_enabled": False,
        "mode": "cache",
    }
    settings.update(overrides)
    return ProxyConfig(**settings)


def _post(client: TestClient, session: str, model: str, messages, tools, stream: bool) -> None:
    payload = {
        "model": model,
        "max_tokens": 20,
        "system": SYSTEM,
        "tools": tools,
        "messages": messages,
    }
    if stream:
        payload["stream"] = True
    response = client.post(
        "/v1/messages",
        json=payload,
        headers={
            "x-api-key": "sk-ant-test",
            "anthropic-version": "2023-06-01",
            "x-headroom-session-id": session,
        },
    )
    assert response.status_code == 200, response.text[:300]
    if stream:
        assert "message_stop" in response.text


def _two_turns(
    app: Any, model: str, tools2: list[dict[str, Any]], *, stream: bool, install=None
) -> list:
    session = f"forensics-{'sse' if stream else 'json'}"
    with TestClient(app) as client:
        if install is not None:
            install(app)  # after startup, which builds the real clients
        _post(client, session, model, TURN1, TOOLS1, stream)
        _post(client, session, model, TURN2, tools2, stream)
    return list(app.state.proxy.metrics.cache_miss_recent)


def _install_upstream(app: Any) -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body.get("stream"):
            return httpx.Response(
                200,
                content="".join(_sse(e) for e in _sse_events(MODEL)).encode(),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(200, json=_message(MODEL))

    mock = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    app.state.proxy.http_client = mock
    app.state.proxy.http_client_h1 = mock


def _backend() -> MagicMock:
    async def fake_send(body: dict, headers: dict) -> BackendResponse:
        return BackendResponse(body=_message(BACKEND_MODEL), status_code=200)

    async def fake_stream(body: dict, headers: dict) -> AsyncIterator[StreamEvent]:
        for event in _sse_events(BACKEND_MODEL):
            yield StreamEvent(event_type=event["type"], data=event, raw_sse=_sse(event))

    mock = MagicMock()
    mock.name = "bedrock"
    mock.send_message = fake_send
    mock.stream_message = fake_stream
    mock.map_model_id = MagicMock(return_value=BACKEND_MODEL)
    mock.supports_model = MagicMock(return_value=True)
    return mock


def _assert_tools_added(rows: list, detail: str) -> None:
    assert len(rows) == 1, rows
    assert rows[0]["reason"] == "prefix_change"
    assert rows[0]["cause"] == "tools_added"
    assert rows[0]["detail"] == detail
    assert rows[0]["rewrite_tokens"] == 3200


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
def test_direct_anthropic_paths_attribute_a_tools_change(stream: bool) -> None:
    rows = _two_turns(
        create_app(_config()),
        MODEL,
        TOOLS1 + [_tool("WebSearch")],
        stream=stream,
        install=_install_upstream,
    )
    _assert_tools_added(rows, "tool:WebSearch")
    assert rows[0]["model"] == MODEL
    assert rows[0]["rewrite_usd"] > 0


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
def test_direct_first_party_deferred_tool_load_is_not_a_key_change(stream: bool) -> None:
    # On the first-party API a deferred tool stays out of the prompt: the
    # lineage continues, and nothing in the key changed.
    rows = _two_turns(
        create_app(_config()),
        MODEL,
        TOOLS1 + [_tool("WebSearch", deferred=True)],
        stream=stream,
        install=_install_upstream,
    )
    assert all(row["cause"] != "tools_added" for row in rows), rows


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
def test_backend_paths_attribute_a_tools_change(stream: bool) -> None:
    with patch("headroom.proxy.server.AnyLLMBackend", return_value=_backend()):
        app = create_app(_config(backend="anyllm", anyllm_provider="anthropic"))
        rows = _two_turns(app, BACKEND_MODEL, TOOLS1 + [_tool("WebSearch")], stream=stream)
    _assert_tools_added(rows, "tool:WebSearch")


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
def test_backend_paths_count_a_deferred_tool_load(stream: bool) -> None:
    # A translating backend sends deferred tools eagerly, so loading one does
    # change the key the provider caches on.
    with patch("headroom.proxy.server.AnyLLMBackend", return_value=_backend()):
        app = create_app(_config(backend="anyllm", anyllm_provider="anthropic"))
        rows = _two_turns(
            app, BACKEND_MODEL, TOOLS1 + [_tool("Glob", deferred=True)], stream=stream
        )
    _assert_tools_added(rows, "tool:Glob")


def _nested(depth: int) -> dict[str, Any]:
    schema: dict[str, Any] = {}
    for _ in range(depth):
        schema = {"properties": schema}
    return schema


@pytest.mark.parametrize("backend", [False, True], ids=["direct", "backend"])
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
def test_a_request_that_cannot_be_fingerprinted_is_still_answered(
    stream: bool, backend: bool
) -> None:
    """``_post`` asserts the 200; both turns are answered and the miss is counted."""
    tools = [{**_tool("Read"), "input_schema": _nested(600)}]
    if backend:
        with patch("headroom.proxy.server.AnyLLMBackend", return_value=_backend()):
            app = create_app(_config(backend="anyllm", anyllm_provider="anthropic"))
            rows = _two_turns(app, BACKEND_MODEL, tools, stream=stream)
    else:
        rows = _two_turns(
            create_app(_config()), MODEL, tools, stream=stream, install=_install_upstream
        )
    assert len(rows) == 1 and rows[0]["cause"] == "unknown", rows


@pytest.mark.parametrize("backend", [False, True], ids=["direct", "backend"])
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
def test_a_skipped_snapshot_does_not_count_one_key_change_twice(
    monkeypatch: pytest.MonkeyPatch, stream: bool, backend: bool
) -> None:
    """Turn 2 adds a tool and its injected memory cannot be stripped; turn 3 only continues."""
    from headroom.proxy.handlers import anthropic, streaming

    calls: list[int] = []

    def second_is_ambiguous(messages, injected):
        calls.append(1)
        return None if len(calls) == 2 else messages

    for module in (anthropic, streaming):
        monkeypatch.setattr(module, "strip_injected_memory_for_snapshot", second_is_ambiguous)
    tools2 = TOOLS1 + [_tool("WebSearch")]
    turn3 = TURN2 + [
        {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
        {"role": "user", "content": [{"type": "text", "text": "and again"}]},
    ]
    model = BACKEND_MODEL if backend else MODEL
    with patch("headroom.proxy.server.AnyLLMBackend", return_value=_backend()):
        overrides = {"backend": "anyllm", "anyllm_provider": "anthropic"} if backend else {}
        app = create_app(_config(**overrides))
        with TestClient(app) as client:
            if not backend:
                _install_upstream(app)
            for messages, tools in ((TURN1, TOOLS1), (TURN2, tools2), (turn3, tools2)):
                _post(client, "ambiguous", model, messages, tools, stream)
    assert len(calls) == 3
    rows = list(app.state.proxy.metrics.cache_miss_recent)
    assert [row["cause"] for row in rows] == ["tools_added"], rows


@pytest.fixture
def attributions(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[tuple[Any, Any]]]:
    """The beacon on (to a closed loopback port), and what each turn's capture was told."""
    from headroom.proxy import turn_telemetry
    from headroom.telemetry import session, turns

    monkeypatch.setenv("HEADROOM_BEACON", "on")
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
    monkeypatch.setenv("HEADROOM_TELEMETRY_ENDPOINT", "http://127.0.0.1:9/v1/logs")
    monkeypatch.setattr(session, "_aggregator", None)
    turns.reset_conversations()
    seen: list[tuple[Any, Any]] = []
    note = turn_telemetry.TurnCapture.note_cache_attribution

    def spy(self: Any, attribution: Any) -> None:
        note(self, attribution)
        seen.append((self, attribution))

    monkeypatch.setattr(turn_telemetry.TurnCapture, "note_cache_attribution", spy)
    yield seen
    turn_telemetry.drain()
    turns.reset_conversations()


@pytest.mark.parametrize("backend", [False, True], ids=["direct", "backend"])
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
def test_a_miss_reaches_both_the_diagnosis_and_the_turn_telemetry(
    attributions: list[tuple[Any, Any]], stream: bool, backend: bool
) -> None:
    """One classification per turn feeds ``/stats`` and the beacon's turn capture."""
    tools2 = TOOLS1 + [_tool("WebSearch")]
    if backend:
        with patch("headroom.proxy.server.AnyLLMBackend", return_value=_backend()):
            app = create_app(_config(backend="anyllm", anyllm_provider="anthropic"))
            rows = _two_turns(app, BACKEND_MODEL, tools2, stream=stream)
    else:
        rows = _two_turns(
            create_app(_config()), MODEL, tools2, stream=stream, install=_install_upstream
        )
    _assert_tools_added(rows, "tool:WebSearch")

    assert [noted.is_miss for _, noted in attributions] == [False, True]
    capture, noted = attributions[1]
    assert capture is not attributions[0][0], "each turn has its own capture"
    assert (noted.reason, noted.cause, noted.cause_detail) == (
        "prefix_change",
        "tools_added",
        "tool:WebSearch",
    )
    assert (capture._cache_miss, capture._expected_cached) == ("prefix_change", 3200)


class _RecallOnSecondTurn:
    """Adds text to turn 2's last user message just before it is sent, as injected memory is."""

    def on_pipeline_event(self, event: Any) -> Any:
        from headroom.pipeline import PipelineStage

        if event.stage is PipelineStage.PRE_SEND and len(event.messages or ()) == 3:
            event.messages[-1]["content"][0]["text"] += "\n\nrecalled"
        return event


@pytest.mark.parametrize("backend", [False, True], ids=["direct", "backend"])
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
def test_a_skipped_snapshot_blames_no_change_that_did_not_happen(
    monkeypatch: pytest.MonkeyPatch,
    attributions: list[tuple[Any, Any]],
    stream: bool,
    backend: bool,
) -> None:
    """Turn 2 goes out with injected memory that cannot be stripped, so its snapshot is
    skipped. Turns 2 and 3 both miss, and neither is blamed on a rewritten message."""
    from headroom.proxy.handlers import anthropic, streaming

    forwarded: list[str] = []

    def second_is_ambiguous(messages, injected):
        forwarded.append(json.dumps(messages))
        return None if len(forwarded) == 2 else messages

    for module in (anthropic, streaming):
        monkeypatch.setattr(module, "strip_injected_memory_for_snapshot", second_is_ambiguous)
    turn3 = TURN2 + [
        {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
        {"role": "user", "content": [{"type": "text", "text": "and again"}]},
    ]
    model = BACKEND_MODEL if backend else MODEL
    with patch("headroom.proxy.server.AnyLLMBackend", return_value=_backend()):
        overrides = {"backend": "anyllm", "anyllm_provider": "anthropic"} if backend else {}
        app = create_app(_config(mode="token", **overrides))
        app.state.proxy.pipeline_extensions.add(_RecallOnSecondTurn())
        with TestClient(app) as client:
            if not backend:
                _install_upstream(app)
            for messages in (TURN1, TURN2, turn3):
                _post(client, "ambiguous", model, messages, TOOLS1, stream)
    assert ["recalled" in sent for sent in forwarded] == [False, True, False]
    rows = list(app.state.proxy.metrics.cache_miss_recent)
    # Only the proxy's own cache_control marker moved between the compared messages.
    unexplained = ("unknown", "messages:no_visible_content_change")
    assert [(row["cause"], row["detail"]) for row in rows] == [unexplained] * 2, rows
    assert [noted.is_miss for _, noted in attributions] == [False, True, True]
    assert [noted.cause for _, noted in attributions[1:]] == ["unknown", "unknown"]


@pytest.mark.parametrize("backend", [False, True], ids=["direct", "backend"])
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
def test_a_rejected_request_leaves_its_miss_to_the_retry(
    attributions: list[tuple[Any, Any]], stream: bool, backend: bool
) -> None:
    """Turn 2 adds a tool and is refused, then sent again: one miss, for the answered request."""
    refusal = {"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}}
    asked: list[int] = []

    def refused() -> bool:
        asked.append(1)
        return len(asked) == 2

    translating = _backend()
    real_send, real_stream = translating.send_message, translating.stream_message

    async def send(body: dict, headers: dict) -> BackendResponse:
        if refused():
            return BackendResponse(body=refusal, status_code=400, error="bad")
        return await real_send(body, headers)

    async def stream_events(body: dict, headers: dict) -> AsyncIterator[StreamEvent]:
        if refused():
            yield StreamEvent(event_type="error", data=refusal, raw_sse=_sse(refusal))
            return
        async for event in real_stream(body, headers):
            yield event

    def upstream(request: httpx.Request) -> httpx.Response:
        if refused():
            return httpx.Response(400, json=refusal)
        if stream:
            content = "".join(_sse(e) for e in _sse_events(MODEL)).encode()
            return httpx.Response(
                200, content=content, headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(200, json=_message(MODEL))

    translating.send_message, translating.stream_message = send, stream_events
    overrides = {"backend": "anyllm", "anyllm_provider": "anthropic"} if backend else {}
    tools2 = TOOLS1 + [_tool("WebSearch")]
    with patch("headroom.proxy.server.AnyLLMBackend", return_value=translating):
        app = create_app(_config(**overrides))
        with TestClient(app) as client:
            mock = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
            app.state.proxy.http_client = app.state.proxy.http_client_h1 = mock
            for messages, tools in ((TURN1, TOOLS1), (TURN2, tools2), (TURN2, tools2)):
                client.post(
                    "/v1/messages",
                    json={
                        "model": BACKEND_MODEL if backend else MODEL,
                        "max_tokens": 20,
                        "system": SYSTEM,
                        "tools": tools,
                        "messages": messages,
                        "stream": stream,
                    },
                    headers={
                        "x-api-key": "sk-ant-test",
                        "anthropic-version": "2023-06-01",
                        "x-headroom-session-id": "refused",
                    },
                )
    assert len(asked) == 3
    _assert_tools_added(list(app.state.proxy.metrics.cache_miss_recent), "tool:WebSearch")
    assert [noted.is_miss for _, noted in attributions] == [False, True]
