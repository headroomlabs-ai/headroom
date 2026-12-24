"""Below HEADROOM_STATE=full, upstream error bodies stay out of the logs.

An upstream error can echo request content, so the proxy logs its status and
size only; the client still gets the upstream body unchanged.
"""

from __future__ import annotations

import json
import logging
from unittest.mock import AsyncMock, patch

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from headroom.proxy.server import ProxyConfig, create_app  # noqa: E402

CANARY = "CANARY-7f3a"
BODIES = {
    "json": (
        json.dumps({"error": {"message": f"Invalid input {CANARY}"}}).encode(),
        "application/json",
    ),
    "text": (f"bad request {CANARY}".encode(), "text/plain"),
}
ROUTES = {
    "anthropic": ("/v1/messages", {"x-api-key": "test-key", "anthropic-version": "2023-06-01"}),
    "openai": ("/v1/chat/completions", {"authorization": "Bearer test-key"}),
}


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _attach_capture() -> tuple[_Capture, logging.Logger, int]:
    # Attached after proxy startup: startup reconfigures headroom.* logging.
    target = logging.getLogger("headroom")
    handler = _Capture()
    previous = target.level
    target.addHandler(handler)
    target.setLevel(logging.DEBUG)
    return handler, target, previous


def _app():
    config = ProxyConfig(
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        image_optimize=False,
    )
    return create_app(config)


@pytest.mark.parametrize("state", ["no_content", "none", "full"])
@pytest.mark.parametrize("body_kind", sorted(BODIES))
@pytest.mark.parametrize("route", sorted(ROUTES))
def test_upstream_error_body_is_logged_only_at_full_state(monkeypatch, state, body_kind, route):
    monkeypatch.setenv("HEADROOM_STATE", state)
    content, content_type = BODIES[body_kind]
    path, headers = ROUTES[route]
    upstream = httpx.Response(400, content=content, headers={"content-type": content_type})
    request = {
        "model": "claude-x",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}],
    }

    with patch("headroom.proxy.server.AnyLLMBackend"):
        with TestClient(_app()) as client:
            capture, target, previous = _attach_capture()
            try:
                client.app.state.proxy._retry_request = AsyncMock(return_value=upstream)
                reply = client.post(path, headers=headers, json=request)
            finally:
                target.removeHandler(capture)
                target.setLevel(previous)

    if (route, body_kind) != ("openai", "text"):  # main answers that one 502 already
        assert reply.status_code == 400 and CANARY in reply.text  # client still sees it
    error_lines = [m for m in capture.messages if "UPSTREAM_ERROR" in m]
    assert error_lines and "status=400" in error_lines[0]
    logged = "\n".join(capture.messages)
    assert (CANARY in logged) is (state == "full")


@pytest.mark.parametrize("state", ["no_content", "none"])
async def test_ws_http_fallback_keeps_upstream_error_body_out_of_logs(monkeypatch, state):
    monkeypatch.setenv("HEADROOM_STATE", state)
    with patch("headroom.proxy.server.AnyLLMBackend"):
        proxy = _app().state.proxy
    proxy.http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(400, content=f"bad {CANARY}".encode())
        )
    )
    websocket = AsyncMock()
    capture, target, previous = _attach_capture()
    try:
        await proxy._ws_http_fallback(websocket, {"model": "gpt-x", "input": "hi"}, "", {}, "req-1")
    finally:
        target.removeHandler(capture)
        target.setLevel(previous)
        await proxy.http_client.aclose()

    assert any("WS→HTTP fallback got 400" in m for m in capture.messages)
    assert CANARY not in "\n".join(capture.messages)
    sent = json.loads(websocket.send_text.await_args.args[0])
    assert sent["error"]["message"] == "Upstream returned 400"
