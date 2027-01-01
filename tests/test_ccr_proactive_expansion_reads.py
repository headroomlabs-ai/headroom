"""Proactive expansion must not look like the model asking for an original."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from headroom.cache.backends import InMemoryBackend  # noqa: E402
from headroom.cache.compression_store import (  # noqa: E402
    get_compression_store,
    reset_compression_store,
)
from headroom.proxy.server import ProxyConfig, create_app  # noqa: E402

ORIGINAL = "authentication middleware token validation failed in login handler\n" * 20
REPLY = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-4-5",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 10, "output_tokens": 1},
}


@pytest.fixture
def store():
    reset_compression_store()
    yield get_compression_store(backend=InMemoryBackend())
    reset_compression_store()


@pytest.mark.parametrize(("mode", "expanded"), [("cache", False), ("token", True)])
def test_expansion_is_never_counted_and_skipped_in_cache_mode(store, monkeypatch, mode, expanded):
    key = store.store(ORIGINAL, "authentication middleware token validation", tool_name="Grep")
    reads: list[str] = []
    retrieve = store.retrieve
    monkeypatch.setattr(
        store, "retrieve", lambda key, *a, **kw: (reads.append(key), retrieve(key, *a, **kw))[1]
    )
    sent: list[dict] = []

    async def fake_retry(method, url, headers, body, *args, **kwargs):  # noqa: ANN001
        sent.append(json.loads(json.dumps(body)))
        return httpx.Response(200, json=REPLY)

    config = ProxyConfig(mode=mode, optimize=False, cache_enabled=False, rate_limit_enabled=False)
    with TestClient(create_app(config)) as client:
        client.app.state.proxy._retry_request = fake_retry
        response = client.post(
            "/v1/messages",
            headers={"x-api-key": "test-key", "x-headroom-cwd": "/work/app"},
            json={
                "model": "claude-haiku-4-5",
                "max_tokens": 16,
                "messages": [
                    {
                        "role": "user",
                        "content": f"[20 lines compressed. Retrieve more: hash={key}]",
                    },
                    {"role": "assistant", "content": "Noted."},
                    {"role": "user", "content": "why does authentication middleware token fail?"},
                ],
            },
        )

    assert response.status_code == 200, response.text
    assert ("login handler" in json.dumps(sent[0])) is expanded
    assert store.get_stats()["total_retrievals"] == 0
    assert reads == ([key] if expanded else [])
