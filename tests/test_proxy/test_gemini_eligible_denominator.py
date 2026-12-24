"""Gemini reports a live-zone denominator for active savings (#4446).

Before this, Gemini passed the whole pre-compression request size as
``attempted_input_tokens`` on both the buffered and streaming paths, while the
Anthropic/OpenAI handlers divide by only the messages compression was allowed
to touch. The aggregation in /stats sums the fields across providers, so the
mixed denominators skewed ``active_savings_percent``.

These tests cover the helper's frozen-prefix rules and drive both Gemini
outcome paths through the real handler with a mocked upstream.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from headroom.proxy.handlers.gemini import _gemini_attempted_input_tokens  # noqa: E402
from headroom.proxy.server import ProxyConfig, create_app  # noqa: E402

MODEL = "gemini-2.5-flash"


@pytest.fixture(autouse=True)
def _allow_python_only_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run these handler tests even when the Rust extension is not built."""
    monkeypatch.setenv("HEADROOM_REQUIRE_RUST_CORE", "false")
    monkeypatch.setattr(
        "headroom.proxy.server._check_rust_core", lambda: ("disabled", "test-python-only")
    )


class _CountingTokenizer:
    def __init__(self, per_message: int = 10) -> None:
        self.per_message = per_message
        self.calls: list[list[dict[str, Any]]] = []

    def count_messages(self, messages: list[dict[str, Any]]) -> int:
        self.calls.append(list(messages))
        return self.per_message * len(messages)


def test_attempted_helper_excludes_untouched_frozen_prefix() -> None:
    tokenizer = _CountingTokenizer()
    original = [
        {"role": "system", "content": "frozen system"},
        {"role": "user", "content": "frozen user"},
        {"role": "user", "content": "live user"},
    ]
    forwarded = [
        original[0],
        original[1],
        {"role": "user", "content": "compressed live user"},
    ]

    attempted = _gemini_attempted_input_tokens(tokenizer, original, forwarded, 2, 300)

    assert attempted == 10
    assert [m["content"] for m in tokenizer.calls[0]] == ["live user"]


def test_attempted_helper_includes_changed_frozen_messages() -> None:
    tokenizer = _CountingTokenizer()
    original = [
        {"role": "system", "content": "raw system"},
        {"role": "user", "content": "raw frozen user"},
        {"role": "user", "content": "live user"},
    ]
    forwarded = [
        {"role": "system", "content": "[z] raw system"},
        original[1],
        {"role": "user", "content": "compressed live user"},
    ]

    attempted = _gemini_attempted_input_tokens(tokenizer, original, forwarded, 2, 300)

    # Replayed/compressed frozen messages are part of tokens_saved, so their
    # original tokens belong in the denominator too.
    assert attempted == 20
    assert [m["content"] for m in tokenizer.calls[0]] == ["raw system", "live user"]


def test_attempted_helper_returns_zero_for_empty_eligible_set() -> None:
    tokenizer = _CountingTokenizer()
    original = [{"role": "user", "content": "frozen"}]
    # Entirely frozen unchanged request: the eligible set is empty, so the
    # helper returns 0 without asking the tokenizer (whose empty-list count can
    # carry priming overhead) and without falling back to the full request.
    assert _gemini_attempted_input_tokens(tokenizer, original, original, 1, 77) == 0
    assert tokenizer.calls == []


def test_attempted_helper_falls_back_when_count_fails() -> None:
    original = [{"role": "user", "content": "live"}]

    class _BrokenTokenizer:
        def count_messages(self, messages: list[dict[str, Any]]) -> int:
            raise RuntimeError("tokenizer failed")

    assert _gemini_attempted_input_tokens(_BrokenTokenizer(), original, original, 0, 77) == 77

    class _ZeroForNonEmptyTokenizer:
        def count_messages(self, messages: list[dict[str, Any]]) -> int:
            return 0

    # A non-empty eligible set that counts as 0 is a count failure, not an
    # empty set: keep the fail-closed full-request fallback.
    assert (
        _gemini_attempted_input_tokens(_ZeroForNonEmptyTokenizer(), original, original, 0, 77) == 77
    )


def test_attempted_helper_replay_excludes_model_reply_beyond_tracker_floor() -> None:
    tokenizer = _CountingTokenizer(per_message=10)
    original = [
        {"role": "user", "content": "prior user prompt"},
        {"role": "assistant", "content": "unchanged model reply"},
        {"role": "user", "content": "new user message"},
    ]
    forwarded = [
        original[0],
        original[1],
        {"role": "user", "content": "short log"},
    ]

    attempted = _gemini_attempted_input_tokens(tokenizer, original, forwarded, 1, 999, replay=True)

    # Replay's live tail is the final span after the assistant message; the
    # unchanged model reply beyond the tracker's floor is not eligible.
    assert attempted == 10
    assert [m["content"] for m in tokenizer.calls[0]] == ["new user message"]


def test_attempted_helper_replay_includes_changed_earlier_spans() -> None:
    tokenizer = _CountingTokenizer(per_message=10)
    original = [
        {"role": "user", "content": "prior user prompt"},
        {"role": "assistant", "content": "model reply"},
        {"role": "user", "content": "new user message"},
    ]
    forwarded = [
        {"role": "user", "content": "[z] prior"},
        original[1],
        {"role": "user", "content": "short log"},
    ]

    attempted = _gemini_attempted_input_tokens(tokenizer, original, forwarded, 1, 999, replay=True)

    # The recompressed earlier span contributes to tokens_saved, so its
    # original tokens belong in the denominator alongside the live tail.
    assert attempted == 20
    assert [m["content"] for m in tokenizer.calls[0]] == [
        "prior user prompt",
        "new user message",
    ]


def test_attempted_helper_replay_respects_model_turn_breaks() -> None:
    tokenizer = _CountingTokenizer(per_message=10)
    original = [
        {"role": "user", "content": "first turn"},
        {"role": "user", "content": "second-turn user"},
        {"role": "user", "content": "new user message"},
    ]

    # A model turn omitted from messages (for example a function call with no
    # text) breaks the span before index 1, so the live tail starts there.
    attempted = _gemini_attempted_input_tokens(
        tokenizer, original, original, 0, 999, replay=True, breaks=frozenset({1})
    )

    assert attempted == 20
    assert [m["content"] for m in tokenizer.calls[0]] == [
        "second-turn user",
        "new user message",
    ]


def test_attempted_helper_replay_without_live_tail_has_empty_eligible_set() -> None:
    tokenizer = _CountingTokenizer()
    original = [
        {"role": "user", "content": "user prompt"},
        {"role": "assistant", "content": "model reply"},
    ]

    # A request ending on an assistant message has no live replay tail.
    assert _gemini_attempted_input_tokens(tokenizer, original, original, 0, 77, replay=True) == 0
    assert tokenizer.calls == []


def _config() -> ProxyConfig:
    return ProxyConfig(
        optimize=True,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
    )


def _request_body() -> dict[str, Any]:
    return {
        "systemInstruction": {"parts": [{"text": "system prompt " * 20}]},
        "contents": [
            {"role": "user", "parts": [{"text": "user request " * 40}]},
            {"role": "model", "parts": [{"text": "model answer " * 40}]},
        ],
    }


def _fake_apply(**kwargs: Any) -> SimpleNamespace:
    frozen = kwargs.get("frozen_message_count") or 0
    out = [
        {**message, "content": f"[z] {message['content']}"}
        if index >= frozen and isinstance(message.get("content"), str)
        else message
        for index, message in enumerate(kwargs["messages"])
    ]
    return SimpleNamespace(
        messages=out,
        transforms_applied=["fake:mark-unfrozen"],
        timing={},
        tokens_before=1000,
        tokens_after=900,
        waste_signals=None,
    )


def _provider(request: httpx.Request) -> httpx.Response:
    usage = {
        "promptTokenCount": 10_000,
        "candidatesTokenCount": 5,
        "cachedContentTokenCount": 0,
    }
    if ":streamGenerateContent" in str(request.url):
        chunks = (
            'data: {"candidates": [{"content": {"role": "model", '
            '"parts": [{"text": "ack"}]}, "finishReason": "STOP"}]}\n\n'
            + f"data: {json.dumps({'usageMetadata': usage})}\n\n"
        )
        return httpx.Response(
            200, content=chunks.encode(), headers={"content-type": "text/event-stream"}
        )
    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": "ack"}]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": usage,
        },
    )


def _install_stubs(proxy):  # noqa: ANN001, ANN202
    outcomes: list[Any] = []

    async def record(outcome):  # noqa: ANN001
        outcomes.append(outcome)

    # The python-only test lifecycle disables optimization; re-enable it so the
    # handler exercises the compression and outcome paths under test.
    proxy.config.optimize = True
    proxy.openai_pipeline.apply = _fake_apply
    proxy.http_client = httpx.AsyncClient(transport=httpx.MockTransport(_provider))
    proxy._record_request_outcome = AsyncMock(side_effect=record)
    tracker = MagicMock()
    proxy._gemini_resolve_prefix_tracker = AsyncMock(return_value=(tracker, 1))

    def replay(optimized_messages, messages, prefix_tracker, frozen_count, tokenizer):  # noqa: ANN001
        return SimpleNamespace(messages=optimized_messages, tokens=None)

    proxy._gemini_replay_forwarded_prefix = MagicMock(side_effect=replay)
    return outcomes


def test_gemini_buffered_uses_live_zone_denominator() -> None:
    app = create_app(_config())
    with TestClient(app) as client:
        proxy = client.app.state.proxy
        outcomes = _install_stubs(proxy)
        response = client.post(
            f"/v1beta/models/{MODEL}:generateContent?key=test-key",
            json=_request_body(),
        )

    assert response.status_code == 200, response.text[:300]
    assert len(outcomes) == 1
    outcome = outcomes[0]
    # Frozen system message is not eligible this turn: the denominator is the
    # original live-zone subset, strictly smaller than the full request.
    assert 0 < outcome.attempted_input_tokens < outcome.original_tokens
    assert outcome.tokens_saved > 0
    assert outcome.attempted_input_tokens >= outcome.tokens_saved


def test_gemini_streaming_uses_live_zone_denominator() -> None:
    app = create_app(_config())
    with TestClient(app) as client:
        proxy = client.app.state.proxy
        outcomes = _install_stubs(proxy)
        response = client.post(
            f"/v1beta/models/{MODEL}:streamGenerateContent?key=test-key&alt=sse",
            json=_request_body(),
        )
        response.read()

    assert response.status_code == 200, response.text[:300]
    assert len(outcomes) == 1
    outcome = outcomes[0]
    assert 0 < outcome.attempted_input_tokens < outcome.original_tokens
    assert outcome.tokens_saved > 0
    assert outcome.attempted_input_tokens >= outcome.tokens_saved


def _replay_body() -> dict[str, Any]:
    return {
        "contents": [
            {"role": "user", "parts": [{"text": "prior user prompt"}]},
            {"role": "model", "parts": [{"text": "unchanged model reply " * 1000}]},
            {"role": "user", "parts": [{"text": "compress this new log line " * 100}]},
        ]
    }


def _shorten_live_tail_apply(calls: list[tuple[int, int]]):  # noqa: ANN202
    def _apply(**kwargs: Any) -> SimpleNamespace:
        frozen = kwargs.get("frozen_message_count") or 0
        messages = kwargs["messages"]
        calls.append((frozen, len(messages)))
        out = [
            (
                {**message, "content": "short log"}
                if index >= frozen
                and isinstance(message.get("content"), str)
                and message["content"].startswith("compress this new log line")
                else message
            )
            for index, message in enumerate(messages)
        ]
        return SimpleNamespace(
            messages=out,
            transforms_applied=["fake:shorten-live-tail"],
            timing={},
            tokens_before=1,
            tokens_after=1,
            waste_signals=None,
        )

    return _apply


@pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streaming"])
def test_gemini_replay_reports_live_tail_denominator(
    monkeypatch: pytest.MonkeyPatch, streaming: bool
) -> None:
    """Replay live tail excludes the unchanged model reply beyond the floor.

    Reproduction from review: ``HEADROOM_PREFIX_MODE=replay``, a tracker freeze
    floor of 1, a long unchanged model answer between the prior user prompt and
    the shortened new user message. Replay runs the pipeline on spans (0, 1)
    and (2, 3); only the final message is eligible, not the model reply.
    """
    monkeypatch.setenv("HEADROOM_PREFIX_MODE", "replay")
    monkeypatch.setenv("HEADROOM_REPLAY_MEMO_MB", "0")
    calls: list[tuple[int, int]] = []

    app = create_app(_config())
    with TestClient(app) as client:
        proxy = client.app.state.proxy
        outcomes = _install_stubs(proxy)
        proxy.openai_pipeline.apply = _shorten_live_tail_apply(calls)
        if streaming:
            response = client.post(
                f"/v1beta/models/{MODEL}:streamGenerateContent?key=test-key&alt=sse",
                json=_replay_body(),
            )
            response.read()
        else:
            response = client.post(
                f"/v1beta/models/{MODEL}:generateContent?key=test-key",
                json=_replay_body(),
            )

    assert response.status_code == 200, response.text[:300]
    assert calls == [(0, 1), (2, 3)]
    assert len(outcomes) == 1
    outcome = outcomes[0]

    from headroom.tokenizers import get_tokenizer

    tokenizer = get_tokenizer(MODEL)
    live_tokens = tokenizer.count_messages(
        [{"role": "user", "content": "compress this new log line " * 100}]
    )
    short_tokens = tokenizer.count_messages([{"role": "user", "content": "short log"}])
    assert outcome.tokens_saved == live_tokens - short_tokens
    assert outcome.attempted_input_tokens == live_tokens
    assert outcome.attempted_input_tokens < outcome.original_tokens
    # The active-savings ratio is computed against the live tail, not diluted
    # by the unchanged model reply beyond the replay boundary.
    assert outcome.tokens_saved / outcome.attempted_input_tokens > 0.9


@pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streaming"])
def test_gemini_fully_frozen_unchanged_request_reports_zero_attempted(
    streaming: bool,
) -> None:
    """An entirely frozen unchanged request has an empty eligible set (zero)."""
    app = create_app(_config())
    with TestClient(app) as client:
        proxy = client.app.state.proxy
        outcomes = _install_stubs(proxy)
        body = {"contents": [{"role": "user", "parts": [{"text": "frozen prompt " * 100}]}]}
        if streaming:
            response = client.post(
                f"/v1beta/models/{MODEL}:streamGenerateContent?key=test-key&alt=sse",
                json=body,
            )
            response.read()
        else:
            response = client.post(
                f"/v1beta/models/{MODEL}:generateContent?key=test-key",
                json=body,
            )

    assert response.status_code == 200, response.text[:300]
    assert len(outcomes) == 1
    outcome = outcomes[0]
    assert outcome.tokens_saved == 0
    assert outcome.original_tokens > 0
    assert outcome.attempted_input_tokens == 0
