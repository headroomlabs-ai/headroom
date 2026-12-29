"""The auth-mode ``CompressionPolicy`` must reach ``/v1/responses`` (#4918).

Chat Completions and Anthropic pass the policy to ``ContentRouter.apply()``.
The Responses adapter sends each text unit to ``ContentRouter.compress()``
instead, so nothing bound the policy there and Subscription traffic wrote to
the shared TOIN learning pool despite ``toin_read_only=True``.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from headroom.proxy.auth_mode import AuthMode  # noqa: E402
from headroom.proxy.handlers.openai import OpenAIHandlerMixin  # noqa: E402
from headroom.proxy.loopback_guard import require_loopback  # noqa: E402
from headroom.proxy.server import ProxyConfig, create_app  # noqa: E402
from headroom.telemetry.toin import TOINConfig, get_toin, reset_toin  # noqa: E402
from headroom.transforms.compression_batches import (  # noqa: E402
    CompressionBatchEntry,
    build_compression_batches,
    compress_batch_with_router,
)
from headroom.transforms.compression_policy import policy_for_mode  # noqa: E402
from headroom.transforms.compression_units import (  # noqa: E402
    CompressionUnit,
    RoutedCompressionUnit,
    compress_unit_with_router,
)
from headroom.transforms.content_router import (  # noqa: E402
    CompressionStrategy,
    ContentRouter,
    RouterCompressionResult,
)
from tests.test_openai_codex_ws_lifecycle import (  # noqa: E402
    _DummyOpenAIHandler,
    _FakeUpstream,
    _FakeWebSocket,
    _first_frame,
    _make_fake_websockets_module,
)

SUBSCRIPTION_HEADERS = {"authorization": "Bearer sk-test", "user-agent": "cursor/1.0"}
PAYG_HEADERS = {"authorization": "Bearer sk-test", "user-agent": "my-app/1.0"}


@pytest.fixture
def fresh_toin(tmp_path):
    reset_toin()
    yield get_toin(TOINConfig(storage_path=str(tmp_path / "toin.json"), auto_save_interval=0))
    reset_toin()


def _writes(toin: Any) -> int:
    return sum(p.total_compressions for p in toin._patterns.values())


def _rows(tag: str = "x", n: int = 80) -> str:
    return json.dumps([{"status": "ok", "tag": tag, "n": i} for i in range(n)])


def _payload(*outputs: str) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for i, output in enumerate(outputs):
        items += [
            {"type": "function_call", "call_id": f"c{i}", "name": "list_jobs", "arguments": "{}"},
            {"type": "function_call_output", "call_id": f"c{i}", "output": output},
        ]
    return {"model": "gpt-4o-mini", "input": items}


class _Words:
    def count_text(self, text: str) -> int:
        return len(text.split())


class _RecordingRouter(ContentRouter):
    """Records the policy bound at each ``compress()`` call."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[Any] = []

    def compress(self, content: str, **_kwargs: Any) -> RouterCompressionResult:
        self.seen.append(self._runtime_compression_policy)
        return RouterCompressionResult(
            compressed=content, original=content, strategy_used=CompressionStrategy.PASSTHROUGH
        )


def _unit(text: str, min_bytes: int = 10) -> CompressionUnit:
    return CompressionUnit(
        text=text,
        provider="openai",
        endpoint="responses",
        role="tool",
        item_type="function_call_output",
        min_bytes=min_bytes,
    )


# ─── Unit and batch adapters ─────────────────────────────────────────────


@pytest.mark.parametrize("deadline", [False, True])
@pytest.mark.parametrize(
    "text",
    ["word " * 200, "word " * 200 + "\n<<ccr:abcdef123456>>\n" + "tail " * 200],
    ids=["plain", "with_ccr_marker"],
)
def test_unit_binds_the_policy_and_restores_it(monkeypatch, text, deadline):
    monkeypatch.setenv("HEADROOM_COMPRESSION_DEADLINE_MS", "60000")
    router = _RecordingRouter()
    policy = policy_for_mode(AuthMode.SUBSCRIPTION)

    compress_unit_with_router(
        _unit(text),
        router=router,
        tokenizer=_Words(),
        compression_policy=policy,
        deadline_started_at=time.perf_counter() if deadline else None,
    )

    assert router.seen and all(seen is policy for seen in router.seen)
    assert router._runtime_compression_policy is None


def test_unit_restores_the_policy_when_the_router_raises():
    router = _RecordingRouter()

    def _boom(*_args: Any, **_kwargs: Any) -> RouterCompressionResult:
        raise RuntimeError("boom")

    router.compress = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="boom"):
        compress_unit_with_router(
            _unit("word " * 200),
            router=router,
            tokenizer=_Words(),
            compression_policy=policy_for_mode(AuthMode.SUBSCRIPTION),
        )

    assert router._runtime_compression_policy is None


def test_batch_binds_the_policy_and_restores_it():
    router = _RecordingRouter()
    policy = policy_for_mode(AuthMode.SUBSCRIPTION)
    entries = [
        CompressionBatchEntry(
            entry_id=f"u{i}",
            routed=RoutedCompressionUnit(unit=_unit(f"small output {i} " * 12, 512), slot=i),
        )
        for i in range(6)
    ]
    batches, _skipped = build_compression_batches(entries, min_batch_bytes=512)
    assert batches

    for batch in batches:
        compress_batch_with_router(
            batch, router=router, tokenizer=_Words(), compression_policy=policy
        )

    assert router.seen == [policy] * len(batches)
    assert router._runtime_compression_policy is None


# ─── Payload adapter: serial and pooled units ────────────────────────────


@pytest.mark.parametrize("parallelism", ["1", "4"])
@pytest.mark.parametrize(
    ("mode", "expect_write"),
    [(AuthMode.SUBSCRIPTION, False), (AuthMode.OAUTH, True), (AuthMode.PAYG, True)],
)
def test_payload_honours_toin_read_only(fresh_toin, monkeypatch, parallelism, mode, expect_write):
    monkeypatch.setenv("HEADROOM_TOOL_OUTPUT_COMPRESSION_PARALLELISM", parallelism)
    handler = OpenAIHandlerMixin()
    handler.openai_pipeline = SimpleNamespace(transforms=[ContentRouter()])
    handler.openai_provider = SimpleNamespace(get_token_counter=lambda _model: _Words())

    result = handler._compress_openai_responses_payload(
        _payload(_rows("a"), _rows("b"), _rows("c")),
        model="gpt-4o-mini",
        request_id="req",
        compression_policy=policy_for_mode(mode),
    )

    assert any("smart_crusher" in t for t in result[3]), "units must reach SmartCrusher"
    assert (_writes(fresh_toin) > 0) is expect_write


# ─── Through the proxy ───────────────────────────────────────────────────


def _app(**config: Any):
    app = create_app(
        ProxyConfig(
            optimize=True,
            cache_enabled=False,
            rate_limit_enabled=False,
            cost_tracking_enabled=False,
            log_requests=False,
            **config,
        )
    )
    app.dependency_overrides[require_loopback] = lambda: None
    return app


def _post_responses(headers: dict[str, str]) -> dict[str, Any]:
    app = _app()
    forwarded: dict[str, Any] = {}

    async def _upstream(method, url, headers, body, stream=False, **kwargs):  # noqa: ANN001, ANN202
        forwarded["body"] = body
        return httpx.Response(
            200,
            json={"id": "r", "output": [], "usage": {"input_tokens": 1, "output_tokens": 1}},
        )

    with TestClient(app) as client:
        client.app.state.proxy._retry_request = _upstream
        response = client.post("/v1/responses", headers=headers, json=_payload(_rows()))
    assert response.status_code == 200, response.text
    return forwarded["body"]


@pytest.mark.parametrize(
    ("headers", "expect_write"),
    [(SUBSCRIPTION_HEADERS, False), (PAYG_HEADERS, True)],
    ids=["subscription", "payg"],
)
def test_http_responses_honours_toin_read_only(fresh_toin, headers, expect_write):
    body = _post_responses(headers)

    assert len(body["input"][1]["output"]) < len(_rows()), "the gate must not stop compression"
    assert (_writes(fresh_toin) > 0) is expect_write


def test_http_responses_enforcement_kill_switch(fresh_toin, monkeypatch):
    monkeypatch.setenv("HEADROOM_PROXY_AUTH_MODE_POLICY_ENFORCEMENT", "disabled")

    _post_responses(SUBSCRIPTION_HEADERS)

    assert _writes(fresh_toin) > 0


@pytest.mark.parametrize(
    ("headers", "read_only"),
    [(SUBSCRIPTION_HEADERS, True), (PAYG_HEADERS, False)],
    ids=["subscription", "payg"],
)
def test_passthrough_responses_passes_the_policy(monkeypatch, headers, read_only):
    app = _app(compress_passthrough=True)
    seen: list[Any] = []

    async def _compress(payload, *, compression_policy=None, **_kwargs):  # noqa: ANN001, ANN202
        seen.append(compression_policy)
        return payload, False, 0, [], None, 0, 0, 0, {}

    def _reply(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True})

    with TestClient(app) as client:
        proxy = client.app.state.proxy
        proxy._compress_openai_responses_payload_in_executor = _compress
        mock_client = httpx.AsyncClient(transport=httpx.MockTransport(_reply))
        proxy.http_client = proxy.http_client_h1 = mock_client
        client.post("/api/custom-proxy/key/v1/responses", headers=headers, json=_payload(_rows()))

    assert [policy.toin_read_only for policy in seen] == [read_only]


@pytest.mark.parametrize(
    ("headers", "read_only"),
    [(SUBSCRIPTION_HEADERS, True), (PAYG_HEADERS, False)],
    ids=["subscription", "payg"],
)
def test_ws_first_and_later_frames_pass_the_policy(monkeypatch, headers, read_only):
    handler = _DummyOpenAIHandler()
    handler.config.optimize = True
    seen: list[Any] = []

    def _compress(payload, *, compression_policy=None, **_kwargs):  # noqa: ANN001, ANN202
        seen.append(compression_policy)
        return payload, False, 0, [], "router_no_compression", 10, 10, 0

    handler._compress_openai_responses_payload = _compress  # type: ignore[method-assign]
    client_ws = _FakeWebSocket(
        frames=[_first_frame(), _first_frame()], headers=headers, hold_after_initial=True
    )
    upstream = _FakeUpstream([], hold_after_events=True)
    monkeypatch.setitem(sys.modules, "websockets", _make_fake_websockets_module(upstream))

    async def _drive() -> None:
        session = asyncio.create_task(handler.handle_openai_responses_ws(client_ws))
        while len(seen) < 2 and not session.done():
            await asyncio.sleep(0.01)
        client_ws.trigger_disconnect()
        await session

    asyncio.run(asyncio.wait_for(_drive(), timeout=10))

    assert [policy.toin_read_only for policy in seen] == [read_only, read_only]
