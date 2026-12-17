"""HTTP-level tests for CCR retrieve-tool interception on /v1/responses (#1877).

`handle_openai_responses` previously had zero CCR/headroom_retrieve wiring:
a `headroom_retrieve` function_call in a Responses API reply passed straight
through to the client, which typically can't resolve it (see issue #1877).
These tests exercise the new interception mirrored from the chat-completions
backend path (`handle_openai_chat` ~2775-2848) — see
tests/test_proxy/test_openai_backend_path.py for that precedent.
"""

from __future__ import annotations

import asyncio
import json
import logging

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
openai = pytest.importorskip("openai")

from unittest.mock import AsyncMock, MagicMock, patch  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402
from openai.types.responses import ResponseErrorEvent  # noqa: E402
from starlette.requests import Request  # noqa: E402

from headroom.cache.compression_store import reset_compression_store  # noqa: E402
from headroom.ccr.tool_injection import CCR_TOOL_NAME  # noqa: E402
from headroom.proxy.loopback_guard import require_loopback  # noqa: E402
from headroom.proxy.server import ProxyConfig, create_app  # noqa: E402

_RETRIEVE_TOOL = {
    "type": "function",
    "name": CCR_TOOL_NAME,
    "description": "Retrieve original content.",
    "parameters": {
        "type": "object",
        "properties": {"hash": {"type": "string"}},
        "required": ["hash"],
    },
}


@pytest.fixture(autouse=True)
def _reset_store():
    reset_compression_store()
    yield
    reset_compression_store()


def _make_app(**overrides):
    config = ProxyConfig(
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        **overrides,
    )
    app = create_app(config)
    app.dependency_overrides[require_loopback] = lambda: None
    return app


def _tool_call_response(url: str, hash_key: str = "abc123def456abc123def456") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "resp_1",
            "object": "response",
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": CCR_TOOL_NAME,
                    "arguments": json.dumps({"hash": hash_key}),
                },
            ],
            "usage": {"input_tokens": 50, "output_tokens": 10},
        },
        request=httpx.Request("POST", url),
    )


def _final_response(url: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "resp_2",
            "object": "response",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Resolved!"}],
                }
            ],
            "usage": {"input_tokens": 60, "output_tokens": 5},
        },
        request=httpx.Request("POST", url),
    )


def _install_two_call_retry(app, hash_key: str = "abc123def456abc123def456"):
    """First upstream call returns a headroom_retrieve function_call, second the resolved reply."""
    server = app.state.proxy
    calls: list[dict] = []

    async def fake_retry(method, url, headers, body, stream=False, **kwargs):
        calls.append({"method": method, "url": url, "headers": dict(headers), "body": body})
        if len(calls) == 1:
            return _tool_call_response(url, hash_key)
        return _final_response(url)

    server._retry_request = fake_retry
    return calls


def test_non_streaming_ccr_tool_call_is_intercepted_and_resolved():
    """A headroom_retrieve function_call in a non-streaming reply is resolved server-side."""
    app = _make_app()
    with TestClient(app) as client:
        server = app.state.proxy
        calls = _install_two_call_retry(app)

        recording_handler = MagicMock()
        recording_handler.has_ccr_tool_calls = MagicMock(return_value=True)
        recording_handler.handle_response = AsyncMock(
            return_value={
                "id": "resp_2",
                "object": "response",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Resolved!"}],
                    }
                ],
            }
        )
        server.ccr_response_handler = recording_handler

        resp = client.post(
            "/v1/responses",
            json={
                "model": "gpt-5-codex",
                "input": "please look this up",
                "tools": [_RETRIEVE_TOOL],
                "stream": False,
            },
            headers={"Authorization": "Bearer sk-test"},
        )

    assert resp.status_code == 200, resp.text
    # Only the initial upstream call happened — continuation is owned by
    # the (mocked) handle_response, not a second real _retry_request call.
    assert len(calls) == 1
    recording_handler.handle_response.assert_awaited_once()
    _args, kwargs = recording_handler.handle_response.call_args
    assert kwargs.get("provider") == "openai_responses"
    body = resp.json()
    assert body["output"][0]["content"][0]["text"] == "Resolved!"
    # The unresolved function_call must not leak to the client.
    assert not any(item.get("type") == "function_call" for item in body["output"])


def test_ccr_intercept_exception_is_reraised_not_swallowed():
    """CCR resolution failure -> 502, NOT a silent fallback to the unresolved tool_call body."""
    app = _make_app()
    with TestClient(app) as client:
        server = app.state.proxy
        _install_two_call_retry(app)

        failing_handler = MagicMock()
        failing_handler.has_ccr_tool_calls = MagicMock(return_value=True)
        failing_handler.handle_response = AsyncMock(side_effect=RuntimeError("ccr-store-blew-up"))
        server.ccr_response_handler = failing_handler

        resp = client.post(
            "/v1/responses",
            json={
                "model": "gpt-5-codex",
                "input": "please look this up",
                "tools": [_RETRIEVE_TOOL],
                "stream": False,
            },
            headers={"Authorization": "Bearer sk-test"},
        )

    failing_handler.handle_response.assert_awaited_once()
    assert resp.status_code == 502, resp.text
    body = resp.json()
    assert "function_call" not in json.dumps(body)


def test_streaming_request_with_retrieve_tool_buffers_upstream_and_streams_final_result():
    """stream:true + headroom_retrieve in tools -> forced buffered stream:false upstream."""
    app = _make_app()
    with TestClient(app) as client:
        server = app.state.proxy
        calls = _install_two_call_retry(app)

        async def _unexpected_stream_response(*args, **kwargs):
            raise AssertionError(
                "_stream_response should not be called when headroom_retrieve "
                "forces the buffered CCR path"
            )

        server._stream_response = _unexpected_stream_response

        resp = client.post(
            "/v1/responses",
            json={
                "model": "gpt-5-codex",
                "input": "please look this up",
                "tools": [_RETRIEVE_TOOL],
                "stream": True,
            },
            headers={"Authorization": "Bearer sk-test"},
        )

    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("text/event-stream")
    # Both upstream calls (initial + CCR continuation) went out with
    # stream forced False so the retrieval round-trip could complete.
    assert len(calls) == 2
    assert calls[0]["body"]["stream"] is False
    assert calls[1]["body"]["stream"] is False
    assert "response.completed" in resp.text
    assert "Resolved!" in resp.text


def test_streaming_request_without_retrieve_tool_uses_normal_stream_path():
    """No headroom_retrieve in tools -> unaffected, still goes through _stream_response."""
    app = _make_app()
    with TestClient(app) as client:
        server = app.state.proxy

        stream_called = {"value": False}

        async def fake_stream_response(*args, **kwargs):
            stream_called["value"] = True
            from fastapi.responses import StreamingResponse

            async def _gen():
                yield b"data: {}\n\n"

            return StreamingResponse(_gen(), media_type="text/event-stream")

        server._stream_response = fake_stream_response

        resp = client.post(
            "/v1/responses",
            json={
                "model": "gpt-5-codex",
                "input": "hello",
                "stream": True,
            },
            headers={"Authorization": "Bearer sk-test"},
        )

    assert resp.status_code == 200, resp.text
    assert stream_called["value"] is True


@pytest.mark.asyncio
async def test_buffered_responses_ccr_withholds_output_until_upstream_resolves():
    """Nothing is sent — no status, no body — until the buffered result exists."""
    app = _make_app()
    body = {
        "model": "gpt-5-codex",
        "input": "please wait",
        "tools": [_RETRIEVE_TOOL],
        "stream": True,
    }
    started = asyncio.Event()
    release = asyncio.Event()
    request_delivered = False

    async def receive():
        # Mirror a real ASGI server: the body arrives once, then the channel
        # stays open because the client is still connected. Returning instantly
        # on every call spins `StreamingResponse.listen_for_disconnect`, which
        # never yields, so the response body would never be scheduled.
        nonlocal request_delivered
        if request_delivered:
            await asyncio.Event().wait()
        request_delivered = True
        return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/responses",
        "raw_path": b"/v1/responses",
        "query_string": b"",
        "headers": [(b"authorization", b"Bearer sk-test")],
        "server": ("testserver", 80),
        "client": ("testclient", 123),
        "root_path": "",
    }

    with TestClient(app):
        server = app.state.proxy

        async def delayed_retry(*args, **kwargs):  # noqa: ANN002, ANN003
            started.set()
            await release.wait()
            return _final_response("https://api.openai.com/v1/responses")

        server._retry_request = delayed_retry
        task = asyncio.create_task(server.handle_openai_responses(Request(scope, receive)))
        await started.wait()
        response = await asyncio.wait_for(asyncio.shield(task), 1)
        events: list[dict] = []

        async def send(message):  # noqa: ANN001
            events.append(message)

        response_task = asyncio.create_task(response(scope, receive, send))
        # Longer than the deleted 1.0s keepalive deadline: an unresolved upstream
        # must still have produced no ASGI message at all.
        await asyncio.sleep(1.1)
        assert events == []
        release.set()
        await response_task

    start = next(event for event in events if event["type"] == "http.response.start")
    assert start["status"] == 200
    bodies = b"".join(event["body"] for event in events if event["type"] == "http.response.body")
    assert b"event: ping" not in bodies
    assert b"Resolved!" in bodies


@pytest.mark.asyncio
async def test_buffered_responses_ccr_preserves_early_failure_status_and_headers():
    app = _make_app()
    body = {
        "model": "gpt-5-codex",
        "input": "fail early",
        "tools": [_RETRIEVE_TOOL],
        "stream": True,
    }

    async def receive():
        return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/responses",
        "raw_path": b"/v1/responses",
        "query_string": b"",
        "headers": [(b"authorization", b"Bearer sk-test")],
        "server": ("testserver", 80),
        "client": ("testclient", 123),
        "root_path": "",
    }

    with TestClient(app):
        server = app.state.proxy

        async def early_failure(*args, **kwargs):  # noqa: ANN002, ANN003
            await asyncio.sleep(0.05)
            return httpx.Response(
                429,
                headers={"retry-after": "7"},
                json={"error": {"message": "slow down"}},
                request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
            )

        server._retry_request = early_failure
        response = await server.handle_openai_responses(Request(scope, receive))
        events: list[dict] = []

        async def send(message):  # noqa: ANN001
            events.append(message)

        await response(scope, receive, send)

    start = next(event for event in events if event["type"] == "http.response.start")
    headers = dict(start["headers"])
    assert start["status"] == 429
    assert headers[b"retry-after"] == b"7"
    assert b": headroom-keepalive\n\n" not in b"".join(
        event["body"] for event in events if event["type"] == "http.response.body"
    )


def test_buffered_responses_ccr_rejects_malformed_success_as_502():
    """A malformed upstream 200 must not become a successful streamed turn."""
    app = _make_app()
    with TestClient(app) as client:
        server = app.state.proxy
        server._retry_request = AsyncMock(
            return_value=httpx.Response(
                200,
                content=b"<html>gateway timeout</html>",
                headers={"content-type": "text/html"},
                request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
            )
        )
        response = client.post(
            "/v1/responses",
            headers={"authorization": "Bearer sk-test"},
            json={
                "model": "gpt-5-codex",
                "input": "fail safely",
                "stream": True,
                "tools": [_RETRIEVE_TOOL],
            },
        )

    assert response.status_code == 502
    assert response.json()["error"]["type"] == "upstream_protocol_error", response.text
    assert b"gateway timeout" not in response.content


@pytest.mark.asyncio
async def test_buffered_responses_ccr_late_failure_emits_sanitized_error_event():
    app = _make_app()
    body = {
        "model": "gpt-5-codex",
        "input": "please wait",
        "tools": [_RETRIEVE_TOOL],
        "stream": True,
    }
    started = asyncio.Event()
    release = asyncio.Event()

    async def receive():
        return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/responses",
        "raw_path": b"/v1/responses",
        "query_string": b"",
        "headers": [(b"authorization", b"Bearer sk-test")],
        "server": ("testserver", 80),
        "client": ("testclient", 123),
        "root_path": "",
    }

    with TestClient(app):
        server = app.state.proxy
        proxy_logger = logging.getLogger("headroom.proxy")
        error_records: list[logging.LogRecord] = []
        log_handler = logging.Handler()
        log_handler.setLevel(logging.ERROR)
        log_handler.emit = error_records.append
        proxy_logger.addHandler(log_handler)

        async def delayed_failure(*args, **kwargs):  # noqa: ANN002, ANN003
            started.set()
            await release.wait()
            raise RuntimeError("boom")

        with patch.object(server.metrics, "record_failed", new_callable=AsyncMock) as record_failed:
            server._retry_request = delayed_failure
            task = asyncio.create_task(server.handle_openai_responses(Request(scope, receive)))
            await started.wait()
            response = await asyncio.wait_for(asyncio.shield(task), 1)
            events: list[dict] = []

            async def send(message):  # noqa: ANN001
                events.append(message)

            response_task = asyncio.create_task(response(scope, receive, send))
            await asyncio.sleep(0)
            assert events == []
            release.set()
            await response_task
            record_failed.assert_awaited_once_with(provider="openai")
        proxy_logger.removeHandler(log_handler)

    start = next(event for event in events if event["type"] == "http.response.start")
    assert start["status"] == 502
    bodies = b"".join(event["body"] for event in events if event["type"] == "http.response.body")
    assert b"An error occurred while processing your request." in bodies
    assert b"boom" not in bodies
    assert events[-1]["more_body"] is False
    assert any(
        record.levelno == logging.ERROR and "RuntimeError: boom" in record.getMessage()
        for record in error_records
    )


@pytest.mark.asyncio
async def test_buffered_responses_ccr_pre_keepalive_exception_returns_json_error():
    app = _make_app()
    body = {
        "model": "gpt-5-codex",
        "input": "fail before keepalive",
        "tools": [_RETRIEVE_TOOL],
        "stream": True,
    }

    async def receive():
        return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/responses",
        "raw_path": b"/v1/responses",
        "query_string": b"",
        "headers": [(b"authorization", b"Bearer sk-test")],
        "server": ("testserver", 80),
        "client": ("testclient", 123),
        "root_path": "",
    }

    with TestClient(app):
        server = app.state.proxy

        async def early_exception(*args, **kwargs):  # noqa: ANN002, ANN003
            raise RuntimeError("boom")

        server._retry_request = early_exception
        response = await server.handle_openai_responses(Request(scope, receive))
        events: list[dict] = []

        async def send(message):  # noqa: ANN001
            events.append(message)

        await response(scope, receive, send)

    start = next(event for event in events if event["type"] == "http.response.start")
    bodies = [event["body"] for event in events if event["type"] == "http.response.body"]
    assert start["status"] == 502
    assert dict(start["headers"])[b"content-type"] == b"application/json"
    payload = json.loads(bodies[-1].decode())
    assert (
        payload["error"]["message"]
        == "An error occurred while processing your request. Please try again."
    )


@pytest.mark.asyncio
async def test_buffered_responses_ccr_post_commit_error_is_a_valid_response_error_event():
    """Past the grace window, a late 429 must arrive as a valid error event.

    The commit already spent the HTTP status, so the failure has to survive as
    a typed stream error. Responses clients validate that frame against
    ``ResponseErrorEvent`` (flat ``type``/``message``/``sequence_number``), and
    openai-python additionally requires the nested ``error`` object to raise
    its typed ``APIError`` instead of handing the frame over as a plain event.
    """
    app = _make_app(buffered_ccr_grace_seconds=0.01)
    body = {
        "model": "gpt-5-codex",
        "input": "please wait",
        "tools": [_RETRIEVE_TOOL],
        "stream": True,
    }

    async def receive():
        return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/responses",
        "raw_path": b"/v1/responses",
        "query_string": b"",
        "headers": [(b"authorization", b"Bearer sk-test")],
        "server": ("testserver", 80),
        "client": ("testclient", 123),
        "root_path": "",
    }

    with TestClient(app):
        server = app.state.proxy

        async def delayed_rate_limit(*args, **kwargs):  # noqa: ANN002, ANN003
            await asyncio.sleep(0.05)
            return httpx.Response(
                429,
                json={"error": {"message": "slow down", "type": "rate_limit_error"}},
                headers={"content-type": "application/json", "retry-after": "1"},
                request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
            )

        server._retry_request = delayed_rate_limit
        response = await server.handle_openai_responses(Request(scope, receive))

        events: list[dict] = []

        async def send(message):  # noqa: ANN001
            events.append(message)

        await response(scope, receive, send)

    start = next(event for event in events if event["type"] == "http.response.start")
    bodies = b"".join(event["body"] for event in events if event["type"] == "http.response.body")
    assert start["status"] == 200, "the grace window already committed the status"
    assert bodies.startswith(b": ping\n\n"), "the heartbeat must open the stream"

    payload = json.loads(bodies.split(b"data: ")[-1].strip())
    assert payload["type"] == "error"
    assert payload["code"] == "rate_limit_exceeded"
    assert payload["message"] == "slow down"
    assert payload["param"] is None
    assert payload["sequence_number"] == 0
    assert payload["error"] == {
        "type": "rate_limit_exceeded",
        "code": "rate_limit_exceeded",
        "message": "slow down",
        "param": None,
    }

    event = ResponseErrorEvent.model_validate(payload)
    assert event.type == "error"
    assert event.code == "rate_limit_exceeded"
    assert event.message == "slow down"
    assert event.sequence_number == 0


@pytest.mark.asyncio
async def test_buffered_responses_ccr_residual_retrieve_call_fails_closed():
    """A retrieve call the handler could not resolve must fail closed.

    Same rule as the Chat twin: before the commit the real 502 and a JSON
    error body are still deliverable, so they win. The wrapper converts the
    same body into the typed Responses SSE frame if SSE is already on the
    wire, which the post-commit test covers.
    """
    app = _make_app()
    url = "https://api.openai.com/v1/responses"
    body = {
        "model": "gpt-5-codex",
        "input": "unresolvable",
        "tools": [_RETRIEVE_TOOL],
        "stream": True,
    }

    delivered = False

    async def receive():
        # After the body, block instead of replaying http.request: a real
        # server-side StreamingResponse parks a disconnect listener on this.
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/responses",
        "raw_path": b"/v1/responses",
        "query_string": b"",
        "headers": [(b"authorization", b"Bearer sk-test")],
        "server": ("testserver", 80),
        "client": ("testclient", 123),
        "root_path": "",
    }

    with TestClient(app):
        server = app.state.proxy
        server._retry_request = AsyncMock(return_value=_tool_call_response(url))
        # Leave the retrieve call unresolved, which is what trips the guard.
        server.ccr_response_handler.handle_response = AsyncMock(
            return_value=_tool_call_response(url).json()
        )

        response = await server.handle_openai_responses(Request(scope, receive))
        events: list[dict] = []

        async def send(message):  # noqa: ANN001
            events.append(message)

        await response(scope, receive, send)

    start = next(event for event in events if event["type"] == "http.response.start")
    assert start["status"] == 502
    assert dict(start["headers"])[b"content-type"] == b"application/json"
    bodies = b"".join(event["body"] for event in events if event["type"] == "http.response.body")
    payload = json.loads(bodies)
    assert payload["error"]["type"] == "server_error"
    assert payload["error"]["code"] == "proxy_error"
    assert payload["error"]["message"] == "Unable to safely complete streamed CCR retrieval."


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("status", [200, 429, 503])
@pytest.mark.parametrize("duplicate_id", [False, True])
def test_responses_bills_hook_and_ccr_continuations(stream, status, duplicate_id):
    from headroom.proxy.turn_hooks import clear_turn_hooks, register_turn_hook

    class Hook:
        async def on_response(self, ctx, response, call_model):
            ctx.tools.append({**_RETRIEVE_TOOL, "name": "restored"})
            reply = await call_model([{"role": "user", "content": "hook result"}])
            return {**reply, "metadata": {"rewritten": True}}

    hook = Hook()
    app = _make_app()
    sent = []

    async def upstream(method, url, headers, body, **kwargs):
        sent.append(body)
        if len(sent) == 2:
            payload = _tool_call_response(url).json()
        elif len(sent) == 3 and status != 200:
            payload = {"error": {"message": "private error"}}
        else:
            payload = _final_response(url).json()
        if len(sent) < 3:
            if duplicate_id:
                payload["id"] = "same"
            else:
                payload.pop("id", None)
        payload["usage"] = {
            "input_tokens": (100_000, 110_000, 210_000)[len(sent) - 1],
            "output_tokens": len(sent),
        }
        return httpx.Response(status if len(sent) == 3 else 200, json=payload)

    register_turn_hook(hook)
    try:
        with TestClient(app) as client:
            proxy = app.state.proxy
            proxy._retry_request = upstream
            capture = proxy._record_request_outcome = AsyncMock()
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-4o",
                    "input": "original",
                    "tools": [_RETRIEVE_TOOL],
                    "stream": stream,
                },
                headers={"Authorization": "Bearer sk-test"},
            )
    finally:
        clear_turn_hooks()

    assert response.status_code == status, response.text
    assert CCR_TOOL_NAME not in response.text
    assert "private error" not in response.text
    assert sent[2]["input"][0]["content"] == "hook result"
    assert sent[2]["tools"][-1]["name"] == "restored"
    capture.assert_awaited_once()
    outcome = capture.await_args.args[0]
    assert outcome.status_code == status
    assert outcome.provider_input_tokens == 420_000
    assert outcome.output_tokens == 6
    assert [call.billed_tokens for call in outcome.billed_calls] == [100_000, 110_000, 210_000]


@pytest.mark.parametrize("owned", [False, True])
def test_responses_retrieval_ownership_and_in_place_hook(owned):
    from headroom.proxy.turn_hooks import clear_turn_hooks, register_turn_hook

    class Hook:
        async def on_response(self, ctx, response, call_model):
            response["output"] = _final_response("https://example.com").json()["output"]

    app = _make_app(ccr_handle_responses=owned)
    proxy = app.state.proxy
    reply = _tool_call_response("https://example.com")
    proxy._retry_request = AsyncMock(return_value=reply)
    if owned:
        register_turn_hook(Hook())
    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={"model": "gpt-4o", "input": "hi", "tools": [_RETRIEVE_TOOL]},
                headers={"Authorization": "Bearer sk-test"},
            )
    finally:
        clear_turn_hooks()

    assert response.status_code == 200, response.text
    expected = _final_response("https://example.com") if owned else reply
    assert response.json()["output"] == expected.json()["output"]
    proxy._retry_request.assert_awaited_once()
