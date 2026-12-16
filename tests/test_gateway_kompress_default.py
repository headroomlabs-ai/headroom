"""In-request Kompress on the gateway path (``POST /v1/compress``) is off by default.

``HEADROOM_GATEWAY_KOMPRESS=1`` opts back in; the direct proxy's own pipelines keep
Kompress either way. Kompress is counted at the remote-endpoint seam, so no model
has to be installed: ``HEADROOM_KOMPRESS_ENDPOINT`` makes every router reach for
``RemoteKompressCompressor.compress``.
"""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from headroom.proxy.server import ProxyConfig, create_app
from headroom.transforms.kompress_compressor import KompressResult
from headroom.transforms.kompress_remote import RemoteKompressCompressor

PROSE = " ".join(
    "The deployment notes explain that the service retried each request after the upstream "
    "timed out, logged the failure for the operator, and kept processing the queued jobs "
    f"from the shared bucket while the worker pool recovered in step {i}."
    for i in range(60)
)


def _messages() -> list[dict]:
    return [
        {"role": "user", "content": "Read the deployment notes."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_notes", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": PROSE},
        {"role": "assistant", "content": "I read them."},
        {"role": "user", "content": "What did the service do after a timeout?"},
    ]


@pytest.fixture
def kompress_calls(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []

    def fake_compress(self, content: str, *args, **kwargs) -> KompressResult:
        calls.append(len(content.split()))
        words = content.split()
        kept = " ".join(words[: len(words) // 2])
        return KompressResult(
            compressed=kept,
            original=content,
            original_tokens=len(words),
            compressed_tokens=len(kept.split()),
            compression_ratio=0.5,
            model_used="fake",
        )

    monkeypatch.setenv("HEADROOM_KOMPRESS_ENDPOINT", "https://kompress.example.invalid")
    monkeypatch.setattr(RemoteKompressCompressor, "compress", fake_compress)
    return calls


def _post(proxy: dict | None = None, **config) -> dict:
    proxy_config = ProxyConfig(
        optimize=True,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        **(proxy or {}),
    )
    with TestClient(
        create_app(proxy_config), base_url="http://127.0.0.1", client=("127.0.0.1", 12345)
    ) as client:
        response = client.post(
            "/v1/compress",
            json={"messages": _messages(), "model": "gpt-4o", "config": config},
        )
    assert response.status_code == 200
    return response.json()


def test_gateway_request_runs_no_kompress_by_default(
    kompress_calls: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HEADROOM_GATEWAY_KOMPRESS", raising=False)
    _post()
    assert kompress_calls == []


def test_gateway_kompress_opt_in_runs_kompress(
    kompress_calls: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HEADROOM_GATEWAY_KOMPRESS", "1")
    data = _post()
    assert kompress_calls, "the opted-in gateway pipeline never reached Kompress"
    assert data["tokens_saved"] > 0


def test_lossy_inline_mode_still_asks_for_kompress(
    kompress_calls: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HEADROOM_GATEWAY_KOMPRESS", raising=False)
    _post(mode="lossy_inline")
    assert kompress_calls


def test_opt_in_never_overrides_disable_kompress(
    kompress_calls: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HEADROOM_GATEWAY_KOMPRESS", "1")
    _post(proxy={"disable_kompress_openai": True})
    assert kompress_calls == []


def test_explicit_kompress_selection_keeps_it_when_unset(
    kompress_calls: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HEADROOM_GATEWAY_KOMPRESS", raising=False)
    _post(proxy={"compressors": {"kompress"}})
    assert kompress_calls


def test_explicit_off_wins_over_a_kompress_selection(
    kompress_calls: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HEADROOM_GATEWAY_KOMPRESS", "0")
    _post(proxy={"compressors": {"kompress"}})
    assert kompress_calls == []
