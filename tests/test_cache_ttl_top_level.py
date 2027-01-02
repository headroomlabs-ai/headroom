"""A top-level ``cache_control`` TTL must count as the request's cache TTL.

Anthropic's automatic caching puts one ``cache_control`` on the request body
itself; the API places that breakpoint on the last cacheable block. A body-level
``{"type": "ephemeral", "ttl": "1h"}`` therefore caches for an hour, exactly
like a block-level 1h marker. ``anthropic_cache_ttl_seconds`` read only system
and message markers, so such a request was treated as 5m: its tracker was
swept at 600 s, the net-cost gate decayed P_alive on a 300 s TTL and priced
writes at x1.25 instead of x2.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from headroom.transforms.cold_prefix import anthropic_cache_ttl_seconds

MODEL = "claude-opus-4-6"
TTL_1H = {"type": "ephemeral", "ttl": "1h"}
TTL_5M = {"type": "ephemeral", "ttl": "5m"}
EPHEMERAL = {"type": "ephemeral"}
PLAIN = [{"role": "user", "content": "hello"}]


@pytest.fixture(autouse=True)
def _clear_cc_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "DISABLE_PROMPT_CACHING",
        "DISABLE_PROMPT_CACHING_OPUS",
        "DISABLE_PROMPT_CACHING_SONNET",
        "ENABLE_PROMPT_CACHING_1H",
        "FORCE_PROMPT_CACHING_5M",
    ):
        monkeypatch.delenv(name, raising=False)


def _block_marked(marker: dict) -> list[dict]:
    return [{"role": "user", "content": [{"type": "text", "text": "x", "cache_control": marker}]}]


def test_top_level_1h_is_one_hour() -> None:
    assert anthropic_cache_ttl_seconds(MODEL, PLAIN, None, TTL_1H) == 3600


def test_top_level_5m_and_bare_ephemeral_are_five_minutes() -> None:
    assert anthropic_cache_ttl_seconds(MODEL, PLAIN, None, TTL_5M) == 300
    assert anthropic_cache_ttl_seconds(MODEL, PLAIN, None, EPHEMERAL) == 300


def test_no_marker_anywhere_keeps_the_default() -> None:
    assert anthropic_cache_ttl_seconds(MODEL, PLAIN) == 300
    assert anthropic_cache_ttl_seconds(MODEL, PLAIN, None, None) == 300


def test_top_level_without_ttl_still_honours_the_env_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENABLE_PROMPT_CACHING_1H", "1")
    assert anthropic_cache_ttl_seconds(MODEL, PLAIN, None, EPHEMERAL) == 3600


def test_disabled_caching_wins_over_a_top_level_marker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DISABLE_PROMPT_CACHING", "1")
    assert anthropic_cache_ttl_seconds(MODEL, PLAIN, None, TTL_1H) is None


@pytest.mark.parametrize(
    ("top", "block", "expected"),
    [
        # Longest TTL wins, wherever the 1h marker sits.
        (TTL_1H, EPHEMERAL, 3600),
        (TTL_1H, TTL_5M, 3600),
        (TTL_5M, TTL_1H, 3600),
        (EPHEMERAL, TTL_1H, 3600),
        (TTL_5M, TTL_5M, 300),
    ],
)
def test_mixed_with_block_level_markers_longest_wins(top: dict, block: dict, expected: int) -> None:
    assert anthropic_cache_ttl_seconds(MODEL, _block_marked(block), None, top) == expected


def test_top_level_mixed_with_system_marker() -> None:
    system = [{"type": "text", "text": "sys", "cache_control": EPHEMERAL}]
    assert anthropic_cache_ttl_seconds(MODEL, PLAIN, system, TTL_1H) == 3600


@pytest.mark.parametrize("bad", ["1h", ["1h"], {"type": "ephemeral", "ttl": 3600}])
def test_malformed_top_level_marker_is_ignored(bad: object) -> None:
    assert anthropic_cache_ttl_seconds(MODEL, PLAIN, None, bad) == 300


@pytest.mark.parametrize("bad_messages", [None, "hello", 5, [None, "x"]])
def test_top_level_marker_survives_malformed_messages(bad_messages: object) -> None:
    assert anthropic_cache_ttl_seconds(MODEL, bad_messages, None, TTL_1H) == 3600


# --------------------------------------------------------------------- handlers

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from headroom.proxy.server import ProxyConfig, create_app  # noqa: E402


def _client() -> TestClient:
    config = ProxyConfig(
        optimize=True,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        ccr_inject_tool=False,
        ccr_handle_responses=False,
        ccr_context_tracking=False,
        image_optimize=False,
    )
    return TestClient(create_app(config))


def _passthrough_pipeline(seen: list) -> object:
    def _apply(**kwargs):  # noqa: ANN003, ANN202
        seen.append(kwargs.get("cache_ttl_seconds"))
        return SimpleNamespace(
            messages=kwargs["messages"],
            transforms_applied=[],
            timing={},
            tokens_before=100,
            tokens_after=100,
            waste_signals=None,
        )

    return _apply


HEADERS = {"x-api-key": "test-key", "anthropic-version": "2023-06-01"}


@pytest.mark.parametrize(("marker", "expected"), [(TTL_1H, 3600), (EPHEMERAL, 300)])
def test_messages_handler_resolves_tracker_with_top_level_ttl(marker: dict, expected: int) -> None:
    resolved: list = []
    with _client() as client:
        proxy = client.app.state.proxy
        proxy.config.mode = "token"
        proxy.anthropic_pipeline.apply = _passthrough_pipeline([])
        store = proxy.session_tracker_store
        real_resolve = store.resolve_tracker

        def _spy(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            resolved.append(kwargs.get("cache_ttl_seconds"))
            return real_resolve(*args, **kwargs)

        store.resolve_tracker = _spy

        async def _fake_retry(method, url, headers, body, stream=False, **kwargs):  # noqa: ANN001
            return httpx.Response(
                200,
                json={
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "ok"}],
                    "usage": {"input_tokens": 10, "output_tokens": 3},
                },
            )

        proxy._retry_request = _fake_retry
        response = client.post(
            "/v1/messages",
            headers=HEADERS,
            json={
                "model": "claude-sonnet-4-6",
                "max_tokens": 16,
                "cache_control": marker,
                "messages": PLAIN,
            },
        )

    assert response.status_code == 200
    assert resolved == [expected]


@pytest.mark.parametrize(("marker", "expected"), [(TTL_1H, 3600), (EPHEMERAL, 300)])
def test_batch_handler_passes_top_level_ttl_to_pipeline(marker: dict, expected: int) -> None:
    seen: list = []
    with _client() as client:
        proxy = client.app.state.proxy
        proxy.config.mode = "token"
        proxy.anthropic_pipeline.apply = _passthrough_pipeline(seen)

        async def _fake_retry(method, url, headers, body, stream=False, **kwargs):  # noqa: ANN001
            return httpx.Response(
                200,
                json={
                    "id": "msgbatch_1",
                    "type": "message_batch",
                    "processing_status": "in_progress",
                    "request_counts": {
                        "processing": 1,
                        "succeeded": 0,
                        "errored": 0,
                        "canceled": 0,
                    },
                },
            )

        proxy._retry_request = _fake_retry
        response = client.post(
            "/v1/messages/batches",
            headers=HEADERS,
            json={
                "requests": [
                    {
                        "custom_id": "req-1",
                        "params": {
                            "model": "claude-sonnet-4-6",
                            "max_tokens": 16,
                            "cache_control": marker,
                            "messages": PLAIN,
                        },
                    }
                ]
            },
        )

    assert response.status_code == 200
    assert seen == [expected]


@pytest.mark.parametrize(
    ("provider", "region"),
    [("bedrock", "us-east-1"), ("vertex_ai", "us-east5"), ("openrouter", None)],
)
def test_litellm_backend_ignores_the_top_level_ttl(
    monkeypatch: pytest.MonkeyPatch, provider: str, region: str | None
) -> None:
    # LiteLLMBackend does not forward a top-level cache_control, so the
    # provider caches for its 5m default: the tracker must not plan for 1h.
    import headroom.backends.litellm as litellm_backend

    forwarded: list[dict] = []

    async def _fake_acompletion(**kwargs):  # noqa: ANN003, ANN202
        forwarded.append(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(litellm_backend, "acompletion", _fake_acompletion)
    resolved: list = []
    with _client() as client:
        proxy = client.app.state.proxy
        proxy.config.mode = "token"
        proxy.anthropic_pipeline.apply = _passthrough_pipeline([])
        proxy.anthropic_backend = litellm_backend.LiteLLMBackend(provider=provider, region=region)
        store = proxy.session_tracker_store
        real_resolve = store.resolve_tracker

        def _spy(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            resolved.append(kwargs.get("cache_ttl_seconds"))
            return real_resolve(*args, **kwargs)

        store.resolve_tracker = _spy
        client.post(
            "/v1/messages",
            headers=HEADERS,
            json={
                "model": "claude-sonnet-4-6",
                "max_tokens": 16,
                "cache_control": TTL_1H,
                "messages": PLAIN,
            },
        )

    assert forwarded and "cache_control" not in json.dumps(forwarded, default=str)
    assert resolved == [300]


@pytest.mark.parametrize(("marker", "expected"), [(TTL_1H, 3600), (EPHEMERAL, 300)])
def test_compress_endpoint_session_uses_top_level_ttl(marker: dict, expected: int) -> None:
    seen: list = []
    config = ProxyConfig(
        optimize=True,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        image_optimize=False,
    )
    client = TestClient(
        create_app(config), base_url="http://127.0.0.1", client=("127.0.0.1", 12345)
    )
    with client:
        store = client.app.state.proxy.session_tracker_store
        real_get_or_create = store.get_or_create

        def _spy(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            seen.append(args[2] if len(args) > 2 else kwargs.get("cache_ttl_seconds"))
            return real_get_or_create(*args, **kwargs)

        store.get_or_create = _spy
        response = client.post(
            "/v1/compress",
            json={
                "model": "claude-sonnet-4-6",
                "cache_control": marker,
                "messages": PLAIN,
                "config": {"session_id": "ttl-top-level"},
            },
        )

    assert response.status_code == 200, response.text
    assert seen == [expected]
