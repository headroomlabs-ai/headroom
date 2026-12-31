"""A client-declared model window (``x-headroom-model-context``) sets the compression budget.

Gateway aliases such as OpenCode's ``*-free`` models are unknown to the
built-in tables and to LiteLLM, so the proxy compressed them against a 128K
default when the real window is up to 1M (#4390). The OpenCode plugin knows the
window and sends it per request; these tests pin that both the OpenAI chat and
the Anthropic messages routes use it, and that a bad value is ignored.
"""

from __future__ import annotations

import copy

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from headroom.config import TransformResult  # noqa: E402
from headroom.proxy.helpers import (  # noqa: E402
    MODEL_CONTEXT_HEADER,
    client_context_limit,
    resolve_context_limit,
)
from headroom.proxy.server import ProxyConfig, create_app  # noqa: E402

ALIAS = "minimax-m3.1-flash-free"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1000000", 1_000_000),
        (" 262144 ", 262_144),
        ("1024", 1024),
        ("100000000", 100_000_000),
        ("1023", None),
        ("100000001", None),
        ("0", None),
        ("-5", None),
        ("1e6", None),
        ("1,000,000", None),
        ("abc", None),
        ("", None),
        ("١٠٠٠٠٠٠", None),  # non-ASCII digits are not a header integer
        ("0001000000", 1_000_000),
        # Past Python's int() digit limit: ignored, not raised.
        pytest.param("9" * 4301, None, id="4301-nines"),
        pytest.param("0" * 5000 + "262144", 262_144, id="5000-leading-zeros"),
    ],
)
def test_client_context_limit_parses_only_bounded_decimal_integers(value, expected):
    assert client_context_limit({MODEL_CONTEXT_HEADER: value}) == expected


def test_client_context_limit_absent():
    assert client_context_limit({}) is None
    assert client_context_limit(None) is None


class _Provider:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.calls: list[str] = []

    def get_context_limit(self, model: str) -> int:
        self.calls.append(model)
        return self.limit


def test_resolve_context_limit_prefers_the_declared_window_without_a_lookup():
    provider = _Provider(128_000)
    assert resolve_context_limit(provider, ALIAS, {MODEL_CONTEXT_HEADER: "1000000"}) == 1_000_000
    # The registry is not consulted, so no "Unknown model" warning is logged.
    assert provider.calls == []


def test_resolve_context_limit_falls_back_to_the_provider():
    provider = _Provider(128_000)
    assert resolve_context_limit(provider, ALIAS, {MODEL_CONTEXT_HEADER: "junk"}) == 128_000
    assert resolve_context_limit(provider, ALIAS, {}) == 128_000
    assert provider.calls == [ALIAS, ALIAS]


def _config() -> ProxyConfig:
    return ProxyConfig(
        optimize=True,
        image_optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        prefix_freeze_enabled=False,
        memory_enabled=False,
    )


def _recording_apply(seen: list[dict]):
    def apply(messages, model, **kwargs):
        seen.append({"model": model, "model_limit": kwargs.get("model_limit")})
        return TransformResult(
            messages=messages,
            tokens_before=10,
            tokens_after=10,
            transforms_applied=[],
        )

    return apply


def _long_messages() -> list[dict]:
    return [{"role": "user", "content": "please read this log line carefully " * 300}]


def _openai_reply() -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": ALIAS,
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
    }


def _anthropic_reply() -> dict:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": ALIAS,
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 1},
    }


def _run(path: str, pipeline_attr: str, reply: dict, extra_headers: dict[str, str]):
    seen: list[dict] = []
    outbound: list[dict] = []

    async def fake_retry(method, url, headers, body, *args, **kwargs):
        outbound.append({"headers": dict(headers), "body": copy.deepcopy(body)})
        return httpx.Response(200, json=reply, headers={"content-type": "application/json"})

    app = create_app(_config())
    with TestClient(app) as client:
        proxy = client.app.state.proxy
        proxy._retry_request = fake_retry
        getattr(proxy, pipeline_attr).apply = _recording_apply(seen)
        body: dict = {"model": ALIAS, "messages": _long_messages(), "stream": False}
        if path == "/v1/messages":
            body["max_tokens"] = 16
        resp = client.post(
            path,
            json=body,
            headers={"Authorization": "Bearer test-key", "x-api-key": "test-key", **extra_headers},
        )
    assert resp.status_code == 200, resp.text
    return seen, outbound


ROUTES = [
    pytest.param("/v1/chat/completions", "openai_pipeline", _openai_reply(), id="openai-chat"),
    pytest.param("/v1/messages", "anthropic_pipeline", _anthropic_reply(), id="anthropic-messages"),
]


@pytest.mark.parametrize(("path", "pipeline_attr", "reply"), ROUTES)
def test_declared_window_sets_the_compression_budget(path, pipeline_attr, reply):
    seen, outbound = _run(path, pipeline_attr, reply, {MODEL_CONTEXT_HEADER: "1000000"})

    assert seen, "the compression pipeline never ran"
    assert {call["model_limit"] for call in seen} == {1_000_000}
    # The header is proxy metadata and never reaches the upstream.
    assert outbound
    assert all(
        MODEL_CONTEXT_HEADER not in {k.lower() for k in call["headers"]} for call in outbound
    )


@pytest.mark.parametrize(("path", "pipeline_attr", "reply"), ROUTES)
def test_unusable_declared_window_falls_back_to_the_registry(path, pipeline_attr, reply):
    seen, _ = _run(path, pipeline_attr, reply, {MODEL_CONTEXT_HEADER: "lots"})

    assert seen, "the compression pipeline never ran"
    # An alias the registry does not know resolves to the conservative default.
    assert {call["model_limit"] for call in seen} == {128_000}


# ── Response guards follow the declared window ─────────────────────────────
#
# The Anthropic context guard nudges reported usage up near the model's window
# so a client compacts before a prompt-too-long error. It must use the same
# window compression used: with a 200K registry budget and a 1M declared one,
# 185K input is nowhere near the wall and must reach the client unchanged.

GUARD_MODEL = "kimi-k3"
REGISTRY_LIMIT = 200_000
DECLARED_LIMIT = 1_000_000


def _guard_reply(input_total: int) -> dict:
    return {
        "id": "msg_guard",
        "type": "message",
        "role": "assistant",
        "model": GUARD_MODEL,
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 300,
            "output_tokens": 7,
            "cache_read_input_tokens": input_total - 300,
            "cache_creation_input_tokens": 0,
        },
    }


def _reported(usage: dict) -> int:
    return (
        usage["input_tokens"]
        + usage.get("cache_read_input_tokens", 0)
        + usage.get("cache_creation_input_tokens", 0)
    )


@pytest.fixture
def guard_proxy(monkeypatch):
    from headroom.proxy.context_guard import reset_learned_limits
    from headroom.proxy.loopback_guard import require_loopback

    reset_learned_limits()
    app = create_app(
        ProxyConfig(
            optimize=False,
            cache_enabled=False,
            rate_limit_enabled=False,
            cost_tracking_enabled=False,
            log_requests=False,
        )
    )
    app.dependency_overrides[require_loopback] = lambda: None
    monkeypatch.setattr(
        app.state.proxy.anthropic_provider, "get_context_limit", lambda _m: REGISTRY_LIMIT
    )
    yield app
    reset_learned_limits()


def test_buffered_guard_leaves_usage_below_the_declared_window(guard_proxy):
    payload = _guard_reply(185_000)
    changed = guard_proxy.state.proxy._context_guard_nudge_message(
        payload,
        model=GUARD_MODEL,
        headers={"x-api-key": "sk-test"},
        request_id="guard-below",
        client_beta="",
        declared_context_limit=DECLARED_LIMIT,
    )
    assert not changed
    assert _reported(payload["usage"]) == 185_000


def test_buffered_guard_without_a_declared_window_still_uses_the_registry(guard_proxy):
    from headroom.proxy.context_guard import REPORT_FRACTION

    payload = _guard_reply(185_000)
    changed = guard_proxy.state.proxy._context_guard_nudge_message(
        payload,
        model=GUARD_MODEL,
        headers={"x-api-key": "sk-test"},
        request_id="guard-registry",
        client_beta="",
    )
    assert changed
    assert _reported(payload["usage"]) == int(REGISTRY_LIMIT * REPORT_FRACTION)


def test_buffered_guard_nudges_near_the_declared_window(guard_proxy):
    from headroom.proxy.context_guard import REPORT_FRACTION

    payload = _guard_reply(920_000)
    changed = guard_proxy.state.proxy._context_guard_nudge_message(
        payload,
        model=GUARD_MODEL,
        headers={"x-api-key": "sk-test"},
        request_id="guard-near",
        client_beta="",
        declared_context_limit=DECLARED_LIMIT,
    )
    assert changed
    assert _reported(payload["usage"]) == int(DECLARED_LIMIT * REPORT_FRACTION)


def test_buffered_guard_keeps_the_learned_cap_on_a_declared_window(guard_proxy):
    """A prompt-too-long lesson still caps the window the guard triggers at."""
    from headroom.proxy.context_guard import (
        credential_scope,
        note_prompt_too_long,
    )

    note_prompt_too_long(
        GUARD_MODEL,
        None,
        "prompt is too long: 213021 tokens > 200000 maximum",
        scope=credential_scope("sk-test"),
    )
    payload = _guard_reply(185_000)
    changed = guard_proxy.state.proxy._context_guard_nudge_message(
        payload,
        model=GUARD_MODEL,
        headers={"x-api-key": "sk-test"},
        request_id="guard-learned",
        client_beta="",
        declared_context_limit=DECLARED_LIMIT,
    )
    # Past 90% of the learned 200K wall, so the gauge moves (to 95% of the
    # declared window the client believes in).
    assert changed
    assert _reported(payload["usage"]) > 185_000


def test_buffered_guard_keeps_the_1m_beta_on_a_declared_window(guard_proxy):
    """context-1m raises a smaller declared window, as it does a registry one."""
    payload = _guard_reply(185_000)
    beta = "context-1m-2025-08-07"
    changed = guard_proxy.state.proxy._context_guard_nudge_message(
        payload,
        model=GUARD_MODEL,
        headers={"x-api-key": "sk-test", "anthropic-beta": beta},
        request_id="guard-beta",
        client_beta=beta,
        declared_context_limit=REGISTRY_LIMIT,
    )
    assert not changed
    assert _reported(payload["usage"]) == 185_000


def _post_guarded(app, *, stream: bool, declared: str | None):
    headers = {"x-api-key": "sk-test"}
    if declared is not None:
        headers[MODEL_CONTEXT_HEADER] = declared
    body: dict = {
        "model": GUARD_MODEL,
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hi"}],
    }
    if stream:
        body["stream"] = True
    with TestClient(app) as client:
        return client.post("/v1/messages", json=body, headers=headers)


def _message_start_usage(sse_text: str) -> dict:
    import json

    start = next(
        json.loads(line[len("data:") :])
        for line in sse_text.splitlines()
        if line.startswith("data:") and '"message_start"' in line
    )
    return start["message"]["usage"]


@pytest.mark.parametrize(
    ("input_total", "expected"),
    [
        pytest.param(185_000, 185_000, id="below-declared-unchanged"),
        pytest.param(920_000, 950_000, id="near-declared-nudged"),
    ],
)
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streaming"])
def test_messages_route_guards_against_the_declared_window(
    guard_proxy, stream, input_total, expected
):
    import respx

    from headroom.proxy.anthropic_wire import render_anthropic_sse_response

    reply = _guard_reply(input_total)
    with respx.mock:
        if stream:
            respx.post("https://api.anthropic.com/v1/messages").mock(
                return_value=httpx.Response(
                    200,
                    content=b"".join(render_anthropic_sse_response(reply)),
                    headers={"content-type": "text/event-stream"},
                )
            )
        else:
            respx.post("https://api.anthropic.com/v1/messages").mock(
                return_value=httpx.Response(200, json=reply)
            )
        resp = _post_guarded(guard_proxy, stream=stream, declared=str(DECLARED_LIMIT))

    assert resp.status_code == 200, resp.text
    usage = _message_start_usage(resp.text) if stream else resp.json()["usage"]
    assert _reported(usage) == expected


def test_oversized_declared_window_is_ignored_not_a_500(guard_proxy):
    """A digit string past Python's int() conversion limit must not fail the request."""
    import respx

    with respx.mock:
        respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(200, json=_guard_reply(1_000))
        )
        resp = _post_guarded(guard_proxy, stream=False, declared="9" * 4301)

    assert resp.status_code == 200, resp.text
    assert _reported(resp.json()["usage"]) == 1_000
