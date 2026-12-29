"""Provider-level regression coverage for proxy spend-budget enforcement."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from headroom.proxy.server import ProxyConfig, create_app


def _budget_exhausted_app():  # noqa: ANN202
    return create_app(
        ProxyConfig(
            optimize=False,
            cache_enabled=False,
            rate_limit_enabled=False,
            cost_tracking_enabled=True,
            budget_limit_usd=0.0,
            log_requests=False,
            ccr_inject_tool=False,
            ccr_handle_responses=False,
            ccr_context_tracking=False,
            image_optimize=False,
        )
    )


@pytest.mark.parametrize(
    ("path", "headers", "body"),
    [
        (
            "/v1/messages",
            {"x-api-key": "test-key", "anthropic-version": "2023-06-01"},
            {
                "model": "claude-3-5-sonnet-20241022",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hello"}],
            },
        ),
        (
            "/v1/chat/completions",
            {"authorization": "Bearer test-key"},
            {
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": False,
            },
        ),
        (
            "/v1/responses",
            {"authorization": "Bearer test-key"},
            {"model": "gpt-4o-mini", "input": "hello"},
        ),
        (
            "/v1beta/models/gemini-2.0-flash:generateContent?key=test-key",
            {},
            {"contents": [{"role": "user", "parts": [{"text": "hello"}]}]},
        ),
        (
            "/v1beta/models/gemini-2.0-flash:streamGenerateContent?key=test-key",
            {},
            {"contents": [{"role": "user", "parts": [{"text": "hello"}]}]},
        ),
    ],
)
def test_exhausted_budget_rejects_every_generation_http_route_before_upstream(
    path: str,
    headers: dict[str, str],
    body: dict[str, object],
) -> None:
    upstream_calls: list[str] = []

    with TestClient(
        _budget_exhausted_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 50000)
    ) as client:
        proxy = client.app.state.proxy

        async def _unexpected_retry(method, url, request_headers, request_body, **kwargs):  # noqa: ANN001, ANN202
            upstream_calls.append(str(url))
            raise AssertionError("budget-exhausted request reached the upstream")

        async def _unexpected_stream(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            upstream_calls.append("stream")
            raise AssertionError("budget-exhausted stream reached the upstream")

        proxy._retry_request = _unexpected_retry
        proxy._stream_response = _unexpected_stream

        response = client.post(path, headers=headers, json=body)

    assert response.status_code == 429
    assert response.json()["detail"] == "Budget exceeded for daily period"
    assert upstream_calls == []


class _BudgetDeniedWebSocket:
    def __init__(self) -> None:
        self.headers = {"authorization": "Bearer test-key"}
        self.url = SimpleNamespace(path="/v1/responses")
        self.client = SimpleNamespace(host="127.0.0.1", port=50000)
        self.closed: tuple[int, str] | None = None

    async def close(self, *, code: int, reason: str) -> None:
        self.closed = (code, reason)


def test_exhausted_budget_rejects_responses_websocket_before_upstream() -> None:
    app = _budget_exhausted_app()
    websocket = _BudgetDeniedWebSocket()

    asyncio.run(app.state.proxy.handle_openai_responses_ws(websocket))

    assert websocket.closed == (1008, "Budget exceeded for daily period")


@pytest.mark.asyncio
async def test_responses_websocket_rechecks_budget_between_turns() -> None:
    from tests.test_openai_codex_ws_lifecycle import (
        _DummyOpenAIHandler,
        _FakeUpstream,
        _FakeWebSocket,
        _first_frame,
        _make_fake_websockets_module,
    )

    class _TurnBudget:
        def __init__(self) -> None:
            self.first_turn_recorded = asyncio.Event()

        def check_budget(self) -> tuple[bool, float]:
            return (not self.first_turn_recorded.is_set(), 1.0)

        def budget_denial_detail(self) -> str:
            return "Budget exceeded for daily period"

        def record_tokens(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
            self.first_turn_recorded.set()

    class _TwoTurnWebSocket(_FakeWebSocket):
        def __init__(self, budget: _TurnBudget) -> None:
            super().__init__(frames=[_first_frame(), _first_frame()])
            self._budget = budget
            self._received = 0

        async def receive_text(self) -> str:
            self._received += 1
            if self._received == 2:
                await self._budget.first_turn_recorded.wait()
            return await super().receive_text()

    completed = json.dumps(
        {
            "type": "response.completed",
            "response": {
                "id": "resp-1",
                "model": "gpt-5.4",
                "usage": {"input_tokens": 10, "output_tokens": 2},
            },
        }
    )
    budget = _TurnBudget()
    upstream = _FakeUpstream([completed], hold_after_events=True)
    handler = _DummyOpenAIHandler()
    handler.cost_tracker = budget
    websocket = _TwoTurnWebSocket(budget)
    fake_websockets = _make_fake_websockets_module(upstream)

    with patch.dict(sys.modules, {"websockets": fake_websockets}):
        await handler.handle_openai_responses_ws(websocket)

    assert len(upstream.sent) == 1
    assert websocket.close_code == 1008
    assert websocket.close_reason == "Budget exceeded for daily period"


class _RecordingUpstream:
    """Loopback upstream that records every request path it receives."""

    def __init__(self) -> None:
        self.paths: list[str] = []
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def _answer(self) -> None:
                self.rfile.read(int(self.headers.get("content-length") or 0))
                outer.paths.append(self.path.split("?")[0])
                out = b'{"data": []}'
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            do_GET = do_POST = _answer

            def log_message(self, *args) -> None:  # noqa: ANN002
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


_OPENAI = {"authorization": "Bearer test-key"}
_ANTHROPIC = {"x-api-key": "test-key", "anthropic-version": "2023-06-01"}
_GEMINI = {"x-goog-api-key": "test-key"}
_MSG = [{"role": "user", "content": "hi"}]
_GEMINI_CONTENT = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}

# Every billable POST that is not a chat/messages/generateContent route.
_BILLABLE_ROUTES = [
    pytest.param(
        "/v1/messages/batches",
        _ANTHROPIC,
        {
            "requests": [
                {
                    "custom_id": "a",
                    "params": {"model": "claude-haiku-4-5", "max_tokens": 5, "messages": _MSG},
                }
            ]
        },
        id="anthropic-batches",
    ),
    pytest.param(
        "/v1/batches",
        _OPENAI,
        {
            "input_file_id": "file-x",
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
        },
        id="openai-batches",
    ),
    pytest.param(
        "/v1beta/models/gemini-2.0-flash:batchGenerateContent",
        _GEMINI,
        {
            "batch": {
                "display_name": "b",
                "input_config": {"requests": {"requests": [{"request": _GEMINI_CONTENT}]}},
            }
        },
        id="gemini-batch-generate",
    ),
    pytest.param(
        "/v1/completions",
        _OPENAI,
        {"model": "gpt-3.5-turbo-instruct", "prompt": "hi"},
        id="completions",
    ),
    pytest.param(
        "/v1/embeddings",
        _OPENAI,
        {"model": "text-embedding-3-small", "input": "hi"},
        id="embeddings",
    ),
    pytest.param(
        "/v1/images/generations",
        _OPENAI,
        {"model": "gpt-image-1", "prompt": "x"},
        id="images-generations",
    ),
    pytest.param(
        "/v1/audio/speech",
        _OPENAI,
        {"model": "tts-1", "input": "x", "voice": "alloy"},
        id="audio-speech",
    ),
    pytest.param(
        "/v1/audio/transcriptions",
        _OPENAI,
        {"model": "whisper-1"},
        id="audio-transcriptions",
    ),
    pytest.param(
        "/v1/images/edits",
        _OPENAI,
        {"model": "gpt-image-1", "prompt": "x"},
        id="images-edits",
    ),
    pytest.param(
        "/v1/images/variations",
        _OPENAI,
        {"model": "dall-e-2"},
        id="images-variations",
    ),
    pytest.param(
        "/v1/audio/translations",
        _OPENAI,
        {"model": "whisper-1"},
        id="audio-translations",
    ),
    pytest.param(
        "/v1beta/models/gemini-embedding-001:embedContent",
        _GEMINI,
        {"content": {"parts": [{"text": "hi"}]}},
        id="gemini-embed-content",
    ),
    pytest.param(
        "/v1beta/models/gemini-embedding-001:batchEmbedContents",
        _GEMINI,
        {"requests": [{"model": "models/gemini-embedding-001", "content": _GEMINI_CONTENT}]},
        id="gemini-batch-embed-contents",
    ),
]


def _app_with_upstream(  # noqa: ANN202
    upstream: _RecordingUpstream,
    budget_limit_usd: float,
    bedrock_api_url: str | None = None,
):
    return create_app(
        ProxyConfig(
            openai_api_url=upstream.url,
            anthropic_api_url=upstream.url,
            gemini_api_url=upstream.url,
            bedrock_api_url=bedrock_api_url,
            optimize=False,
            cache_enabled=False,
            rate_limit_enabled=False,
            cost_tracking_enabled=True,
            budget_limit_usd=budget_limit_usd,
            log_requests=False,
            ccr_inject_tool=False,
            ccr_handle_responses=False,
            ccr_context_tracking=False,
            image_optimize=False,
        )
    )


@pytest.mark.parametrize(("path", "headers", "body"), _BILLABLE_ROUTES)
def test_exhausted_budget_rejects_billable_non_generation_routes_before_upstream(
    path: str,
    headers: dict[str, str],
    body: dict[str, object],
) -> None:
    upstream = _RecordingUpstream()
    try:
        with TestClient(
            _app_with_upstream(upstream, budget_limit_usd=0.0),
            base_url="http://127.0.0.1",
            client=("127.0.0.1", 50000),
        ) as client:
            response = client.post(path, headers=headers, json=body)
    finally:
        upstream.close()

    assert response.status_code == 429
    assert response.json()["detail"] == "Budget exceeded for daily period"
    assert upstream.paths == []


@pytest.mark.parametrize(("path", "headers", "body"), _BILLABLE_ROUTES)
def test_budget_with_room_still_forwards_billable_non_generation_routes(
    path: str,
    headers: dict[str, str],
    body: dict[str, object],
) -> None:
    upstream = _RecordingUpstream()
    try:
        with TestClient(
            _app_with_upstream(upstream, budget_limit_usd=1000.0),
            base_url="http://127.0.0.1",
            client=("127.0.0.1", 50000),
        ) as client:
            response = client.post(path, headers=headers, json=body)
    finally:
        upstream.close()

    assert response.status_code != 429
    assert upstream.paths, "request never reached the upstream"


# Bedrock InvokeModel bills the upstream gateway too. #5149 guarded the batch and
# passthrough routes; these two routes kept forwarding with the budget spent.
_BEDROCK_MODEL = "anthropic.claude-3-5-sonnet-20241022-v2:0"
_BEDROCK_BODY = {
    "anthropic_version": "bedrock-2023-05-31",
    "max_tokens": 16,
    "messages": _MSG,
}
_BEDROCK_ROUTES = [
    pytest.param(f"/model/{_BEDROCK_MODEL}/invoke", id="bedrock-invoke"),
    pytest.param(
        f"/model/{_BEDROCK_MODEL}/invoke-with-response-stream",
        id="bedrock-invoke-with-response-stream",
    ),
]


@pytest.mark.parametrize("path", _BEDROCK_ROUTES)
def test_exhausted_budget_rejects_bedrock_invoke_before_upstream(path: str) -> None:
    upstream = _RecordingUpstream()
    try:
        with TestClient(
            _app_with_upstream(upstream, budget_limit_usd=0.0, bedrock_api_url=upstream.url),
            base_url="http://127.0.0.1",
            client=("127.0.0.1", 50000),
        ) as client:
            response = client.post(path, headers=_OPENAI, json=_BEDROCK_BODY)
    finally:
        upstream.close()

    assert response.status_code == 429
    assert response.json()["detail"] == "Budget exceeded for daily period"
    assert upstream.paths == []


@pytest.mark.parametrize("path", _BEDROCK_ROUTES)
def test_budget_with_room_still_forwards_bedrock_invoke(path: str) -> None:
    upstream = _RecordingUpstream()
    try:
        with TestClient(
            _app_with_upstream(upstream, budget_limit_usd=1000.0, bedrock_api_url=upstream.url),
            base_url="http://127.0.0.1",
            client=("127.0.0.1", 50000),
        ) as client:
            response = client.post(path, headers=_OPENAI, json=_BEDROCK_BODY)
    finally:
        upstream.close()

    assert response.status_code != 429
    assert upstream.paths, "request never reached the upstream"


@pytest.mark.parametrize(
    ("path", "headers"),
    [
        ("/v1/models", _OPENAI),
        ("/v1/batches", _OPENAI),
        ("/v1/messages/batches", _ANTHROPIC),
    ],
)
def test_exhausted_budget_leaves_get_metadata_routes_alone(
    path: str,
    headers: dict[str, str],
) -> None:
    upstream = _RecordingUpstream()
    try:
        with TestClient(
            _app_with_upstream(upstream, budget_limit_usd=0.0),
            base_url="http://127.0.0.1",
            client=("127.0.0.1", 50000),
        ) as client:
            response = client.get(path, headers=headers)
    finally:
        upstream.close()

    assert response.status_code == 200
    assert upstream.paths == [path]
