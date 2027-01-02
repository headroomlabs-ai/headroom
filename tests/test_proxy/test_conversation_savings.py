"""Compression is priced as fresh input once per conversation, not once per turn.

OpenAI's ``/v1/responses`` re-sends the whole transcript every turn and the
router recompresses all of it, so a turn's ``tokens_saved`` is the running
total for the conversation. Summing that across turns counts every removed
token again on every remaining turn. Anthropic's ``/v1/messages`` has the same
shape: the client re-sends the raw transcript and the frozen prefix replays its
compressed form.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from headroom.cache.prefix_tracker import PrefixFreezeConfig, SessionTrackerStore
from headroom.proxy.conversation_savings import (
    ConversationSavings,
    TurnLineage,
    get_conversation_savings,
    reset_conversation_savings,
    savings_conversation_key,
)
from headroom.proxy.outcome import RequestOutcome, emit_request_outcome


@pytest.fixture(autouse=True)
def _clean_ledger() -> Any:
    reset_conversation_savings()
    yield
    reset_conversation_savings()


# ── The ledger ─────────────────────────────────────────────────────────


def test_first_turn_of_a_conversation_is_entirely_novel() -> None:
    ledger = ConversationSavings()
    assert ledger.novel("conv-a", 76_020) == 76_020


def test_later_turns_count_only_what_the_total_grew_by() -> None:
    """The measured shape: a turn removes 76k from a transcript whose earlier
    turns already accounted for 62k of it."""
    ledger = ConversationSavings()
    ledger.novel("conv-a", 62_806)
    assert ledger.novel("conv-a", 76_020) == 13_214


def test_a_long_conversation_counts_each_removed_token_once() -> None:
    """The regression itself. Twenty turns of a conversation that removed
    10k tokens on turn one and nothing new after: the old accounting booked
    200k, which is also what made the savings rate exceed its own denominator.
    """
    ledger = ConversationSavings()
    total = sum(ledger.novel("conv-a", 10_000) for _ in range(20))
    assert total == 10_000


def test_conversations_do_not_leak_into_each_other() -> None:
    ledger = ConversationSavings()
    assert ledger.novel("conv-a", 5_000) == 5_000
    assert ledger.novel("conv-b", 8_000) == 8_000
    assert ledger.novel("conv-a", 6_000) == 1_000


def test_a_shrinking_total_is_a_compaction_not_a_negative_saving() -> None:
    """A compaction (or a client dropping history) shrinks the transcript.
    Nothing was removed for the first time, and the next turn must count from
    the new lower base rather than waiting out the old high-water mark."""
    ledger = ConversationSavings()
    ledger.novel("conv-a", 50_000)
    assert ledger.novel("conv-a", 9_000) == 0
    assert ledger.novel("conv-a", 11_000) == 2_000


def test_missing_identity_declines_to_answer() -> None:
    """None means "this path does not distinguish" so the funnel falls back to
    ``tokens_saved`` -- which is already novel-only on every provider that
    freezes its cached prefix. Attributing zero here would silently delete
    real savings."""
    ledger = ConversationSavings()
    assert ledger.novel(None, 5_000) is None
    assert ledger.novel("", 5_000) is None
    assert ledger.novel("conv-a", None) is None


def test_the_oldest_conversation_is_forgotten_first() -> None:
    """Bounded memory. A forgotten conversation re-counts its transcript once,
    which is a one-off overcount, not an unbounded leak."""
    ledger = ConversationSavings(max_conversations=2)
    ledger.novel("conv-a", 1_000)
    ledger.novel("conv-b", 1_000)
    ledger.novel("conv-c", 1_000)  # evicts conv-a, the oldest
    # conv-a is gone, so its transcript is re-counted from zero once. Re-
    # admitting it evicts the next-oldest (conv-b); conv-c stays warm.
    assert ledger.novel("conv-a", 1_000) == 1_000
    assert ledger.novel("conv-c", 1_500) == 500


def test_touching_a_conversation_keeps_it_warm() -> None:
    ledger = ConversationSavings(max_conversations=2)
    ledger.novel("conv-a", 1_000)
    ledger.novel("conv-b", 1_000)
    ledger.novel("conv-a", 2_000)  # conv-a is now the most recent
    ledger.novel("conv-c", 1_000)  # evicts conv-b, not conv-a
    assert ledger.novel("conv-a", 3_000) == 1_000


# ── The funnel ─────────────────────────────────────────────────────────


class _Handler:
    """Minimal stand-in for the parts of HeadroomProxy the funnel touches."""

    def __init__(self) -> None:
        self.metrics = MagicMock()
        self.metrics.record_request = AsyncMock()
        self.cost_tracker = MagicMock()
        self.logger = None


def _responses_outcome(**overrides: Any) -> RequestOutcome:
    defaults: dict[str, Any] = {
        "request_id": "req-1",
        "provider": "openai",
        "model": "gpt-6-astra",
        "original_tokens": 156_260,
        "optimized_tokens": 80_240,
        "output_tokens": 177,
        "tokens_saved": 76_020,
        "attempted_input_tokens": 90_000,
        "cache_read_tokens": 66_304,
        "conversation_key": "conv-a",
        "conversation_tokens_saved": 76_020,
    }
    defaults.update(overrides)
    return RequestOutcome(**defaults)


@pytest.mark.asyncio
async def test_running_totals_mark_what_earlier_turns_removed() -> None:
    """Two turns of one conversation whose running total grew by 13,214. Both
    requests really are that much smaller, so the trackers count the whole
    removal each turn, but they must be told that 62,806 of the second one is
    replay: pricing it as fresh input again is the inflation this prevents."""
    handler = _Handler()
    await emit_request_outcome(
        handler, _responses_outcome(tokens_saved=62_806, conversation_tokens_saved=62_806)
    )
    await emit_request_outcome(handler, _responses_outcome())

    second_call = handler.metrics.record_request.await_args_list[1]
    assert second_call.kwargs["tokens_saved"] == 76_020
    assert second_call.kwargs["replayed_tokens_saved"] == 62_806
    cost_call = handler.cost_tracker.record_tokens.call_args_list[1]
    assert (cost_call.args[1], cost_call.kwargs["replayed_saved"]) == (76_020, 62_806)


@pytest.mark.asyncio
async def test_the_request_log_keeps_the_wire_truth() -> None:
    """Those 76,020 tokens really did leave this request's payload. Per
    request surfaces describe the wire; only running totals de-duplicate."""
    handler = _Handler()
    handler.logger = MagicMock()
    await emit_request_outcome(handler, _responses_outcome(conversation_tokens_saved=62_806))
    await emit_request_outcome(handler, _responses_outcome())

    logged = handler.logger.log.call_args_list[1].args[0]
    assert logged.tokens_saved == 76_020
    assert logged.input_tokens_original == 156_260
    assert logged.input_tokens_optimized == 80_240


@pytest.mark.asyncio
async def test_paths_without_conversation_identity_are_unchanged() -> None:
    """Anthropic and every other handler leave the pair unset. Their
    ``tokens_saved`` is already novel-only, so it must reach the trackers
    untouched however many turns go by."""
    handler = _Handler()
    for _ in range(3):
        await emit_request_outcome(
            handler,
            RequestOutcome(
                request_id="req-1",
                provider="anthropic",
                model="claude-opus-5",
                original_tokens=114_024,
                optimized_tokens=113_566,
                output_tokens=125,
                tokens_saved=458,
                attempted_input_tokens=1_700,
            ),
        )
    assert [
        call.kwargs["tokens_saved"] for call in handler.metrics.record_request.await_args_list
    ] == [458, 458, 458]


@pytest.mark.asyncio
async def test_a_websocket_residual_does_not_re_book_its_session() -> None:
    """The session-end residual carries the same running total the last
    per-turn record already accounted for, so its novel contribution is zero.
    When no per-turn record fired, it carries the whole figure instead."""
    handler = _Handler()
    await emit_request_outcome(handler, _responses_outcome(conversation_tokens_saved=40_000))
    await emit_request_outcome(
        handler,
        _responses_outcome(tokens_saved=0, conversation_tokens_saved=40_000),
    )
    assert handler.metrics.record_request.await_args_list[1].kwargs["tokens_saved"] == 0


@pytest.mark.asyncio
async def test_the_ledger_is_shared_across_requests() -> None:
    """One conversation spans many requests and, on the HTTP path, many
    handler invocations. A per-request ledger would never see turn N-1."""
    get_conversation_savings().novel("conv-a", 70_000)
    handler = _Handler()
    await emit_request_outcome(handler, _responses_outcome())
    assert (
        handler.metrics.record_request.await_args_list[0].kwargs["replayed_tokens_saved"] == 70_000
    )


def test_the_streaming_constructor_carries_the_pair() -> None:
    """Codex streams ``/v1/responses``, so the streaming finalizer is the path
    that actually books most Codex savings. Dropping the pair there would fix
    the accounting only for non-streaming turns."""
    outcome = RequestOutcome.from_stream(
        body={"model": "gpt-6-astra", "input": []},
        provider="openai",
        model="gpt-6-astra",
        request_id="req-1",
        original_tokens=156_260,
        optimized_tokens=80_240,
        output_tokens=177,
        tokens_saved=76_020,
        transforms_applied=[],
        total_latency_ms=1.0,
        overhead_ms=1.0,
        tags={},
        client="codex",
        conversation_key="conv-a",
        conversation_tokens_saved=76_020,
    )
    assert outcome.conversation_key == "conv-a"
    assert outcome.conversation_tokens_saved == 76_020


def test_the_streaming_constructor_defaults_the_pair_off() -> None:
    """Every other streaming caller (Anthropic SSE, Bedrock, OpenAI chat via
    backend) must keep reporting novel-only savings unchanged."""
    outcome = RequestOutcome.from_stream(
        body={"model": "claude-opus-5", "messages": []},
        provider="anthropic",
        model="claude-opus-5",
        request_id="req-1",
        original_tokens=114_024,
        optimized_tokens=113_566,
        output_tokens=125,
        tokens_saved=458,
        transforms_applied=[],
        total_latency_ms=1.0,
        overhead_ms=1.0,
        tags={},
        client="claude-code",
    )
    assert outcome.conversation_key is None
    assert outcome.conversation_tokens_saved is None


# --- identity: real Responses bodies, not an injected key -------------------

_INSTRUCTIONS = "You are Codex, a coding agent running in the user's terminal. " * 20


def _responses_body(text: str, **extra: Any) -> dict[str, Any]:
    return {
        "model": "gpt-6-astra",
        "instructions": _INSTRUCTIONS,
        "input": [{"role": "user", "content": [{"type": "input_text", "text": text}]}],
        "store": False,
        **extra,
    }


def test_shared_instructions_with_distinct_input_are_not_one_conversation() -> None:
    """Two ordinary payloads, same model and instructions, different user
    input. Neither key may merge them: the holdout key seeds on the opener, and
    the savings key yields no identity, or independent sessions would share a
    holdout arm and suppress each other's savings through the process-wide
    ledger."""
    from headroom.proxy.output_savings_policy import conversation_key_from_body

    a_body = _responses_body("fix the failing test")
    b_body = _responses_body("write the release notes")
    assert conversation_key_from_body(a_body) != conversation_key_from_body(b_body)
    a, b = savings_conversation_key(a_body), savings_conversation_key(b_body)
    assert a is None and b is None
    ledger = ConversationSavings()
    assert ledger.novel(a, 100) is None and ledger.novel(b, 100) is None


def test_prompt_cache_key_is_cache_routing_not_identity() -> None:
    """OpenAI documents one prompt_cache_key shared across a user's sessions
    and forks, and across independent single-turn requests. Two conversations
    under one key must not share a running total, so the key alone yields no
    identity; a real session id beside it does, and wins."""
    a = _responses_body("fix the failing test", prompt_cache_key="shared-support-prefix")
    b = _responses_body("write the release notes", prompt_cache_key="shared-support-prefix")
    assert savings_conversation_key(a) is None and savings_conversation_key(b) is None
    a_key = savings_conversation_key(a, session_id="session-0")
    b_key = savings_conversation_key(b, session_id="session-1")
    assert a_key is not None and b_key is not None and a_key != b_key
    assert savings_conversation_key(a, session_id="session-0") == a_key


def test_explicit_ids_and_caller_vouched_sessions() -> None:
    assert savings_conversation_key(_responses_body("x", metadata={"conversation_id": "c-1"}))
    assert savings_conversation_key(_responses_body("x", thread_id="t-1"))
    ws_a = savings_conversation_key(_responses_body("x"), session_id="ws:a")
    ws_b = savings_conversation_key(_responses_body("x"), session_id="ws:b")
    assert ws_a is not None and ws_b is not None and ws_a != ws_b
    frame = {"type": "response.create", "response": _responses_body("x", prompt_cache_key="c")}
    assert savings_conversation_key(frame) == savings_conversation_key(
        _responses_body("x", prompt_cache_key="c")
    )


def _codex_body(text: str, thread_id: str, *, session_id: str = "root-thread") -> dict[str, Any]:
    """Codex's shape: both ids flat in ``client_metadata``, the session id
    being the root thread's id on every request of the session."""
    return _responses_body(text, client_metadata={"session_id": session_id, "thread_id": thread_id})


def test_a_thread_id_wins_over_the_session_beside_it() -> None:
    root = savings_conversation_key(_codex_body("fix it", "root-thread"))
    guardian = savings_conversation_key(_codex_body("review this", "guardian-thread"))
    subagent = savings_conversation_key(_codex_body("explore", "subagent-thread"))
    assert None not in (root, guardian, subagent)
    assert len({root, guardian, subagent}) == 3
    top = _responses_body("x", session_id="s-1", thread_id="t-1")
    assert savings_conversation_key(top) == savings_conversation_key(
        _responses_body("y", thread_id="t-1")
    )


def test_a_side_thread_in_the_session_does_not_re_book_the_root() -> None:
    """Root turns at running totals 1000 then 1200, with the guardian's
    request (total 0) in between. Keyed on the shared session the guardian
    reset the total and the root booked 1000 + 0 + 1200; keyed per thread
    the root books 1000 + 200."""
    ledger = ConversationSavings()
    root = savings_conversation_key(_codex_body("fix it", "root-thread"))
    guardian = savings_conversation_key(_codex_body("review this", "guardian-thread"))
    booked = [ledger.novel(root, 1000), ledger.novel(guardian, 0), ledger.novel(root, 1200)]
    assert booked == [1000, 0, 200]


def test_server_side_state_means_incremental_input() -> None:
    """With ``previous_response_id`` or a ``conversation`` the provider holds
    the history and each payload is a fresh increment: its ``tokens_saved``
    is per-request already, even under an explicit conversation id."""
    assert (
        savings_conversation_key(
            _responses_body("more", prompt_cache_key="conv-1", previous_response_id="resp_1")
        )
        is None
    )
    assert savings_conversation_key(_responses_body("more", conversation="conv_abc")) is None
    assert (
        savings_conversation_key(_responses_body("more", conversation={"id": "conv_abc"})) is None
    )
    assert savings_conversation_key({"model": "gpt-6-astra", "messages": []}) is None


@pytest.mark.asyncio
async def test_pipeline_extensions_read_both_figures_from_the_snapshot() -> None:
    """An extension sees the wire figure and the novel share the totals book,
    so it never has to parse PERF lines to tell re-sent history from new."""
    from headroom.pipeline import PipelineExtensionManager, PipelineStage

    seen: list[Any] = []

    class _Recorder:
        def on_pipeline_event(self, event: Any) -> None:
            if event.stage is PipelineStage.OUTCOME_OBSERVED:
                seen.append(event.outcome)

    handler = _Handler()
    handler.pipeline_extensions = PipelineExtensionManager(extensions=[_Recorder()], discover=False)
    await emit_request_outcome(
        handler, _responses_outcome(tokens_saved=62_806, conversation_tokens_saved=62_806)
    )
    await emit_request_outcome(handler, _responses_outcome())

    assert [(s.tokens_saved, s.novel_tokens_saved) for s in seen] == [
        (62_806, 62_806),
        (76_020, 13_214),
    ]


@pytest.mark.asyncio
async def test_the_snapshot_says_whose_request_it_was() -> None:
    """Project, client, conversation and the pre-compression size reach the
    extension, so it can attribute what it measures without patching core."""
    from headroom.pipeline import PipelineExtensionManager, PipelineStage

    seen: list[Any] = []

    class _Recorder:
        def on_pipeline_event(self, event: Any) -> None:
            if event.stage is PipelineStage.OUTCOME_OBSERVED:
                seen.append(event.outcome)

    handler = _Handler()
    handler.pipeline_extensions = PipelineExtensionManager(extensions=[_Recorder()], discover=False)
    await emit_request_outcome(handler, _responses_outcome(project="web", client="codex"))
    await emit_request_outcome(handler, _responses_outcome(request_id="req-2"))

    assert dict(seen[0].attribution) == {"project": "web", "client": "codex"}
    assert seen[0].conversation_key == "conv-a"
    assert seen[0].original_tokens == 156_260
    assert dict(seen[1].attribution) == {}


# ── Anthropic /v1/messages: the client re-sends the raw transcript ─────


def test_anthropic_replayed_history_is_fresh_input_once() -> None:
    """Claude Code re-sends the raw conversation every turn and the proxy
    compresses the same old tool result again, so each request's diff is the
    conversation's running total. Booking that per turn re-counted the first
    removal on every later request (#5069), and priced each re-count as fresh
    input when it would have been a cache read (#5092).
    """
    import json
    from types import SimpleNamespace

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from headroom.proxy.server import ProxyConfig, create_app

    model = "claude-sonnet-4-6"
    big = "tool output line that compresses away " * 400

    def apply(**kwargs: Any) -> SimpleNamespace:
        compressed = [
            {**m, "content": "compressed"} if m.get("content") == big else m
            for m in kwargs["messages"]
        ]
        return SimpleNamespace(
            messages=compressed,
            transforms_applied=["test_strip"],
            timing={},
            tokens_before=100,
            tokens_after=80,
            waste_signals=None,
        )

    payload = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "ok"}],
        "model": model,
        "usage": {"input_tokens": 10, "output_tokens": 2},
    }
    upstream = MagicMock(status_code=200, headers={"content-type": "application/json"})
    upstream.content = json.dumps(payload).encode()
    upstream.text = json.dumps(payload)
    upstream.json.return_value = payload

    turns = [{"role": "user", "content": big}]
    app = create_app(
        ProxyConfig(
            optimize=True,
            cache_enabled=False,
            rate_limit_enabled=False,
            cost_tracking_enabled=False,
            mode="token",
        )
    )
    booked: list[int] = []
    with TestClient(app) as client:
        proxy = client.app.state.proxy
        proxy.anthropic_pipeline.apply = MagicMock(side_effect=apply)
        proxy._retry_request = AsyncMock(return_value=upstream)
        for follow_up in ("first", "second", "third"):
            r = client.post(
                "/v1/messages", json={"model": model, "max_tokens": 16, "messages": turns}
            )
            assert r.status_code == 200, r.text
            booked.append(
                (proxy.metrics.tokens_saved_total, proxy.metrics.new_input_saved_tokens_total)
            )
            turns = [
                *turns,
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": follow_up},
            ]

    totals, fresh = zip(*booked, strict=True)
    assert totals[0] > 1000, "the first turn's removal must be booked"
    # Every request is that much smaller, so tokens count on every turn ...
    assert totals[2] == 3 * totals[0], booked
    # ... but only the first is compression of new input; the rest is replay.
    assert fresh[2] == fresh[0] == totals[0], booked


# ── OpenAI /v1/chat/completions: same replayed transcript ──────────────


def test_openai_chat_replayed_history_is_fresh_input_once() -> None:
    """Chat-completions clients re-send the raw transcript too, so the
    request's diff is the conversation's running total and must be booked
    once, not once per turn (#5069)."""
    import json
    from types import SimpleNamespace

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from headroom.proxy.server import ProxyConfig, create_app

    model = "gpt-4o"
    big = "tool output line that compresses away " * 400

    def apply(**kwargs: Any) -> SimpleNamespace:
        compressed = [
            {**m, "content": "compressed"} if m.get("content") == big else m
            for m in kwargs["messages"]
        ]
        return SimpleNamespace(
            messages=compressed,
            transforms_applied=["test_strip"],
            timing={},
            tokens_before=100,
            tokens_after=80,
            waste_signals=None,
        )

    payload = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    }
    upstream = MagicMock(status_code=200, headers={"content-type": "application/json"})
    upstream.content = json.dumps(payload).encode()
    upstream.text = json.dumps(payload)
    upstream.json.return_value = payload

    turns = [{"role": "user", "content": big}]
    app = create_app(
        ProxyConfig(
            optimize=True,
            cache_enabled=False,
            rate_limit_enabled=False,
            cost_tracking_enabled=False,
            mode="token",
        )
    )
    booked: list[int] = []
    with TestClient(app) as client:
        proxy = client.app.state.proxy
        proxy.openai_pipeline.apply = MagicMock(side_effect=apply)
        proxy._retry_request = AsyncMock(return_value=upstream)
        for follow_up in ("first", "second", "third"):
            r = client.post(
                "/v1/chat/completions",
                json={"model": model, "messages": turns},
                headers={"authorization": "Bearer sk-test"},
            )
            assert r.status_code == 200, r.text
            booked.append(
                (proxy.metrics.tokens_saved_total, proxy.metrics.new_input_saved_tokens_total)
            )
            turns = [
                *turns,
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": follow_up},
            ]

    totals, fresh = zip(*booked, strict=True)
    assert totals[0] > 1000, "the first turn's removal must be booked"
    # Every request is that much smaller, so tokens count on every turn ...
    assert totals[2] == 3 * totals[0], booked
    # ... but only the first is compression of new input; the rest is replay.
    assert fresh[2] == fresh[0] == totals[0], booked


# --- Anthropic /v1/messages (#5069) -------------------------------------------


def _anthropic_outcome(tokens_saved: int, **overrides: Any) -> RequestOutcome:
    defaults: dict[str, Any] = {
        "request_id": "req-1",
        "provider": "anthropic",
        "model": "claude-opus-5",
        "original_tokens": 40_000 + tokens_saved,
        "optimized_tokens": 40_000,
        "output_tokens": 125,
        "tokens_saved": tokens_saved,
        "attempted_input_tokens": 40_000 + tokens_saved,
        "conversation_key": "anthropic:lineage-a",
        "conversation_tokens_saved": tokens_saved,
    }
    defaults.update(overrides)
    return RequestOutcome(**defaults)


@pytest.mark.asyncio
async def test_anthropic_noop_turns_do_not_re_book_the_frozen_prefix(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The shape reported in #5069: consecutive noop turns of one Claude Code
    session all logged ``tok_saved=856``, because the replayed prefix keeps the
    first turn's compression. Every request keeps its total, only the growth is
    novel, and the PERF line says so with ``tok_novel``."""
    handler = _Handler()
    with caplog.at_level("INFO", logger="headroom.proxy"):
        for turn, saved in enumerate([856, 856, 856, 856, 2_342], start=1):
            parent = turn - 1 if turn > 1 else None
            await emit_request_outcome(
                handler,
                _anthropic_outcome(saved, conversation_lineage=_lineage((turn, parent), saved)),
            )

    assert _totals(handler) == [856, 856, 856, 856, 2_342]
    assert _novel(handler) == [856, 0, 0, 0, 1_486]
    perf = [r.getMessage() for r in caplog.records if " PERF " in r.getMessage()]
    assert len(perf) == 5
    assert "tok_novel" not in perf[0]  # equal to tok_saved: not repeated
    assert "tok_saved=856 tok_novel=0 " in perf[1]
    assert "tok_saved=2342 tok_novel=1486 " in perf[4]


def _anthropic_app(monkeypatch: pytest.MonkeyPatch, outcomes: list[Any]) -> Any:
    pytest.importorskip("fastapi")
    from headroom.proxy.loopback_guard import require_loopback
    from headroom.proxy.server import ProxyConfig, create_app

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

    async def _spy(_self: Any, outcome: Any, *a: Any, **kw: Any) -> None:
        outcomes.append(outcome)

    monkeypatch.setattr(type(app.state.proxy), "_record_request_outcome", _spy, raising=True)
    return app


def test_anthropic_handler_keys_savings_by_conversation_lineage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The handler must hand the funnel the pair: one key per conversation,
    stable across its turns, and the request's ``tokens_saved`` as the running
    total. Without it the funnel falls back to booking ``tokens_saved`` every
    turn, which is the #5069 inflation."""
    httpx = pytest.importorskip("httpx")
    respx = pytest.importorskip("respx")
    from fastapi.testclient import TestClient

    outcomes: list[Any] = []
    app = _anthropic_app(monkeypatch, outcomes)
    reply = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 100, "output_tokens": 1},
    }
    headers = {"x-api-key": "sk-ant-test", "anthropic-version": "2023-06-01"}
    turn_one = [{"role": "user", "content": "first question in conversation A"}]
    turn_two = [
        *turn_one,
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "follow-up in conversation A"},
    ]
    other = [{"role": "user", "content": "an unrelated conversation B"}]

    with respx.mock:
        respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(200, json=reply)
        )
        with TestClient(app) as client:
            for messages in (turn_one, turn_two, other):
                result = client.post(
                    "/v1/messages",
                    json={"model": "claude-sonnet-4-5", "max_tokens": 16, "messages": messages},
                    headers=headers,
                )
                assert result.status_code == 200

    first, second, unrelated = outcomes
    assert first.conversation_key and first.conversation_key.startswith("anthropic:")
    assert first.conversation_lineage is not None
    assert first.conversation_lineage.parent_turn is None
    assert second.conversation_key == first.conversation_key
    assert second.conversation_lineage is not None
    assert second.conversation_lineage.parent_turn == first.conversation_lineage.turn
    assert unrelated.conversation_key != first.conversation_key
    assert unrelated.conversation_lineage is not None
    assert unrelated.conversation_lineage.parent_turn is None


def test_anthropic_handler_names_no_turn_over_the_lineage_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Over-cap conversations share the overflow tracker, so the handler must
    not name a parent turn on it."""
    httpx = pytest.importorskip("httpx")
    respx = pytest.importorskip("respx")
    from fastapi.testclient import TestClient

    outcomes: list[Any] = []
    app = _anthropic_app(monkeypatch, outcomes)
    reply = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 100, "output_tokens": 1},
    }
    headers = {"x-api-key": "sk-ant-test", "anthropic-version": "2023-06-01"}

    with respx.mock:
        respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(200, json=reply)
        )
        with TestClient(app) as client:
            store = client.app.state.proxy.session_tracker_store
            store._default_config.max_lineages_per_session = 1
            for text in ("conversation A", "conversation B", "conversation C"):
                result = client.post(
                    "/v1/messages",
                    json={
                        "model": "claude-sonnet-4-5",
                        "max_tokens": 16,
                        "messages": [{"role": "user", "content": text}],
                    },
                    headers=headers,
                )
                assert result.status_code == 200

    first, *over_cap = outcomes
    assert first.conversation_lineage is not None
    for outcome in over_cap:
        assert outcome.conversation_lineage is None


# --- Anthropic: conversation identity versus tracker reuse -------------------


def _user(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


def _extend(history: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    return [*history, {"role": "assistant", "content": "ok"}, _user(text)]


def _lineage(
    turn: tuple[int, int | None], total: int, matured: tuple[tuple[str, int], ...] = ()
) -> TurnLineage:
    return TurnLineage(*turn, total=total, matured=matured)


def _totals(handler: _Handler) -> list[int]:
    return [call.kwargs["tokens_saved"] for call in handler.metrics.record_request.await_args_list]


def _novel(handler: _Handler) -> list[int]:
    """The part of each booked total priced as fresh input."""
    return [
        call.kwargs["tokens_saved"] - call.kwargs["replayed_tokens_saved"]
        for call in handler.metrics.record_request.await_args_list
    ]


async def _booked(
    store: SessionTrackerStore,
    requests: list[tuple[list[dict[str, Any]], int]],
    *,
    running_totals: list[int] | None = None,
) -> list[int]:
    """Resolve each ``(history, tokens_saved)`` request as the handler does, each
    in its own context like a proxied request, check the funnel books every
    request's ``tokens_saved``, and return the novel part of each. The lineage's
    running total is ``tokens_saved`` unless given."""
    handler = _Handler()

    async def send(history: list[dict[str, Any]], saved: int, total: int) -> None:
        tracker = store.resolve_tracker("session", "anthropic", messages=history)
        turn = tracker.savings_turn()
        tracker.update_from_response(
            cache_read_tokens=0, cache_write_tokens=2_000, messages=history
        )
        await emit_request_outcome(
            handler,
            _anthropic_outcome(
                saved,
                conversation_key=f"anthropic:{tracker.savings_key}",
                conversation_tokens_saved=total,
                conversation_lineage=_lineage(turn, total) if turn else None,
            ),
        )

    totals = running_totals or [saved for _, saved in requests]
    for (history, saved), total in zip(requests, totals, strict=True):
        await asyncio.create_task(send(history, saved, total))
    assert _totals(handler) == [saved for _, saved in requests]
    return _novel(handler)


@pytest.mark.asyncio
async def test_a_tracker_shared_with_freezing_disabled_keeps_the_series_split() -> None:
    """No parent turn can be named, so the split stays the running series'."""
    store = SessionTrackerStore(PrefixFreezeConfig(enabled=False))
    first, second = [_user("prompt A")], [_user("prompt B")]

    novel = await _booked(store, [(first, 1_000), (second, 1_000), (_extend(first, "more"), 1_200)])

    assert novel == [1_000, 0, 200]


@pytest.mark.asyncio
async def test_over_cap_conversations_keep_the_series_split() -> None:
    store = SessionTrackerStore(PrefixFreezeConfig(max_lineages_per_session=1))
    kept = [_user("keeps the only lineage")]
    over_b, over_c = [_user("over cap B")], [_user("over cap C")]

    novel = await _booked(
        store,
        [
            (kept, 500),
            (over_b, 1_000),
            (over_c, 1_000),
            (_extend(over_b, "more"), 1_000),
            (_extend(kept, "more"), 700),
        ],
    )

    # The established lineage still counts only what grew.
    assert novel == [500, 1_000, 0, 0, 200]


@pytest.mark.asyncio
async def test_identical_standalone_requests_book_every_request() -> None:
    request = [_user("judge this answer")]

    booked = await _booked(SessionTrackerStore(), [(request, 1_000)] * 3)

    assert booked == [1_000, 1_000, 1_000]


@pytest.mark.asyncio
async def test_a_continued_conversation_books_only_the_growth() -> None:
    one = [_user("first question")]
    two = _extend(one, "second")
    three = _extend(two, "third")

    booked = await _booked(SessionTrackerStore(), [(one, 856), (two, 856), (three, 2_342)])

    assert booked == [856, 0, 1_486]


@pytest.mark.asyncio
async def test_forks_of_one_turn_are_each_measured_from_that_turn() -> None:
    """Two lines off a shared first turn, as with templated fan-outs or a side
    query: neither is differenced against the other's total."""
    one = [_user("shared opening")]
    line_a, line_b = _extend(one, "line A"), _extend(one, "line B")

    booked = await _booked(SessionTrackerStore(), [(one, 1_000), (line_a, 5_000), (line_b, 3_000)])

    assert booked == [1_000, 4_000, 2_000]


@pytest.mark.asyncio
async def test_a_resend_of_a_continuation_does_not_re_book_the_prefix() -> None:
    one = [_user("first question")]
    two = _extend(one, "second")

    booked = await _booked(
        SessionTrackerStore(),
        [(one, 1_000), (two, 1_300), (two, 1_300), (_extend(two, "third"), 1_300)],
    )

    assert booked == [1_000, 300, 300, 0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("turns", "expected"),
    [
        # A resend of a first turn that matured a Read (600 of the 1,000).
        (
            [((1, None), 1_000, True), ((2, None), 1_000, True), ((3, 2), 1_000, True)],
            [1_000, 400, 0],
        ),
        # A resend of a later turn: its parent holds 700 of other compression,
        # more than the Read, and not the marker.
        (
            [
                ((1, None), 700, False),
                ((2, 1), 1_300, True),
                ((3, 1), 1_300, True),
                ((4, 3), 1_300, True),
            ],
            [700, 600, 0, 0],
        ),
        # A sibling of the maturing turn books only what else is new to it.
        (
            [((1, None), 700, False), ((2, 1), 1_300, True), ((3, 1), 1_500, True)],
            [700, 600, 200],
        ),
        # The maturing turn nets nothing (text it added offsets the Read), so a
        # sibling still books the Read, once.
        (
            [((1, None), 0, False), ((2, 1), 0, True), ((3, 1), 600, True), ((4, 1), 600, True)],
            [0, 0, 600, 0],
        ),
        # It nets part of the Read: a sibling books only the rest.
        (
            [
                ((1, None), 0, False),
                ((2, 1), 250, True),
                ((3, 1), 600, True),
                ((4, 3), 600, True),
                ((5, 1), 600, True),
            ],
            [0, 250, 350, 0, 0],
        ),
        # A descendant of the maturing turn recovers the offset: neither its
        # resend nor a sibling of the maturing turn books the Read again.
        (
            [
                ((1, None), 0, False),
                ((2, 1), 0, True),
                ((3, 2), 600, True),
                ((4, 2), 600, True),
                ((5, 1), 600, True),
            ],
            [0, 0, 600, 0, 0],
        ),
        (
            [
                ((1, None), 0, False),
                ((2, 1), 250, True),
                ((3, 2), 600, True),
                ((4, 2), 600, True),
                ((5, 1), 600, True),
            ],
            [0, 250, 350, 0, 0],
        ),
        # A sibling books the Read first: the recovery under the maturing turn
        # then books nothing.
        (
            [((1, None), 0, False), ((2, 1), 0, True), ((3, 1), 600, True), ((4, 2), 600, True)],
            [0, 0, 600, 0],
        ),
        # Text added after the Read was booked offsets it, then goes away.
        (
            [((1, None), 0, False), ((2, 1), 600, True), ((3, 2), 0, True), ((4, 3), 600, True)],
            [0, 600, 0, 0],
        ),
    ],
)
async def test_a_credited_matured_read_is_not_booked_again(
    turns: list[tuple[tuple[int, int | None], int, bool]], expected: list[int]
) -> None:
    handler = _Handler()
    for turn, total, holds_read in turns:
        await emit_request_outcome(
            handler,
            _anthropic_outcome(
                total,
                conversation_lineage=_lineage(
                    turn, total, (("toolu_read", 600),) if holds_read else ()
                ),
            ),
        )

    assert _totals(handler) == [total for _, total, _ in turns]
    assert _novel(handler) == expected


@pytest.mark.asyncio
async def test_a_read_recovering_an_offset_is_priced_as_replay() -> None:
    """Each request reports its wire removal, the replayed Read included.
    Temporary added context offsets 350 of the Read, then goes away: the
    recovery is in that request's total, but priced as replay, since the Read
    was already credited as new input on the turn it matured."""
    handler = _Handler()
    for turn, total, saved in [((1, None), 600, 600), ((2, 1), 250, 250), ((3, 2), 600, 600)]:
        await emit_request_outcome(
            handler,
            _anthropic_outcome(
                saved,
                conversation_tokens_saved=total,
                conversation_lineage=_lineage(turn, total, (("read", 600),)),
            ),
        )

    assert _totals(handler) == [600, 250, 600]
    assert _novel(handler) == [600, 0, 0]


@pytest.mark.asyncio
async def test_a_failed_maturing_turn_leaves_the_read_to_be_booked_by_the_retry() -> None:
    handler = _Handler()
    handler.metrics.record_failed = AsyncMock()
    matured = (("toolu_read", 600),)
    for turn, total, status, on_wire in [
        ((1, None), 700, 200, ()),
        ((2, 1), 1_300, 529, matured),
        ((3, 1), 1_300, 200, matured),
    ]:
        await emit_request_outcome(
            handler,
            _anthropic_outcome(
                total,
                status_code=status,
                conversation_lineage=_lineage(turn, total, on_wire),
            ),
        )

    assert _novel(handler) == [700, 600]


@pytest.mark.asyncio
async def test_a_rewritten_tail_match_keeps_the_series_split() -> None:
    """It reuses a lineage without naming the turn it continues, so it is not a
    first turn either: the running series' split stands."""
    shared = [{"type": "text", "text": f"block {i}"} for i in range(10)]
    one, two = (
        [{"role": "user", "content": [*shared[:8], {"type": "text", "text": t}, *shared[8:]]}]
        for t in ("old tail", "new tail")
    )
    store = SessionTrackerStore()

    booked = await _booked(store, [(one, 1_000), (two, 700)], running_totals=[1_000, 1_000])

    assert len(store._lineages["session"]) == 1, "setup: the rewrite did not match the lineage"
    assert booked == [1_000, 0]


@pytest.mark.asyncio
async def test_a_resend_after_a_restart_is_not_a_first_turn(tmp_path: Any) -> None:
    """The restored turn's parent was not saved, so no parent is claimed and
    the running series' split stands."""
    request = [_user("first question")]
    path = str(tmp_path / "state.json")
    before = SessionTrackerStore()
    await _booked(before, [(request, 1_000)])
    assert before.save_state(path) == 1
    restored = SessionTrackerStore()
    assert restored.load_state(path) == 1

    tracker = restored.resolve_tracker("session", "anthropic", messages=request)

    turn = tracker.savings_turn()
    assert turn is not None and turn[1] == 0


def _from_parent(
    ledger: ConversationSavings,
    key: str,
    total: int,
    turn: tuple[int, int | None],
    matured: tuple[tuple[str, int], ...] = (),
    *,
    otherwise: int = 0,
) -> int | None:
    return ledger.novel_from_parent(
        key, _lineage(turn, total, matured), limit=1_000_000, otherwise=otherwise
    )


def test_an_unrecorded_parent_turn_is_not_continuity() -> None:
    ledger = ConversationSavings()
    assert _from_parent(ledger, "lineage", 900, (2, 1)) is None
    assert _from_parent(ledger, "lineage", 1_000, (3, 2)) == 100


@pytest.mark.parametrize(
    ("first_total", "expected"),
    [(0, [0, 0, 300]), (100, [0, 100, 200]), (300, [0, 300, 0])],
)
def test_a_sibling_books_what_the_first_did_not_credit_to_a_matured_read(
    first_total: int, expected: list[int]
) -> None:
    ledger = ConversationSavings()
    matured = (("read", 300),)

    booked = [
        _from_parent(ledger, "lineage", 0, (1, None)),
        _from_parent(ledger, "lineage", first_total, (2, 1), matured),
        _from_parent(ledger, "lineage", 300, (3, 1), matured),
    ]

    assert booked == expected


def test_a_recovery_books_a_read_before_the_other_growth_beside_it() -> None:
    ledger = ConversationSavings()
    matured = (("read", 300),)

    booked = [
        _from_parent(ledger, "lineage", 0, (1, None)),
        _from_parent(ledger, "lineage", 0, (2, 1), matured),
        _from_parent(ledger, "lineage", 500, (3, 2), matured),
        _from_parent(ledger, "lineage", 300, (4, 1), matured),
    ]

    assert booked == [0, 0, 500, 0]


def test_an_unknown_parent_credits_a_read_only_what_the_request_books() -> None:
    ledger = ConversationSavings()
    matured = (("read", 300),)
    _from_parent(ledger, "lineage", 0, (1, None))

    assert _from_parent(ledger, "lineage", 300, (3, 2), matured, otherwise=100) is None
    assert _from_parent(ledger, "lineage", 300, (4, 1), matured) == 200


def test_a_newly_matured_read_is_booked_while_an_older_offset_persists() -> None:
    ledger = ConversationSavings()
    one, two = ("one", 600), ("two", 350)

    booked = [
        _from_parent(ledger, "lineage", 600, (1, None), (one,)),
        _from_parent(ledger, "lineage", 250, (2, 1), (one,)),
        _from_parent(ledger, "lineage", 600, (3, 2), (one, two)),
        _from_parent(ledger, "lineage", 600, (4, 3), (one, two)),
    ]

    assert booked == [600, 0, 350, 0]


@pytest.mark.parametrize(("total", "expected"), [(950, 350), (650, 350), (500, 250)])
def test_growth_is_a_newly_matured_read_before_an_older_recovery(total: int, expected: int) -> None:
    ledger = ConversationSavings()
    one, two = ("one", 600), ("two", 350)
    _from_parent(ledger, "lineage", 600, (1, None), (one,))
    _from_parent(ledger, "lineage", 250, (2, 1), (one,))

    assert _from_parent(ledger, "lineage", total, (3, 2), (one, two)) == expected


def test_a_new_read_a_sibling_booked_is_not_booked_again_beside_a_recovery() -> None:
    ledger = ConversationSavings()
    one, two = ("one", 600), ("two", 350)
    _from_parent(ledger, "lineage", 600, (1, None), (one,))
    _from_parent(ledger, "lineage", 250, (2, 1), (one,))
    assert _from_parent(ledger, "lineage", 950, (3, 1), (one, two)) == 350

    assert _from_parent(ledger, "lineage", 950, (4, 2), (one, two)) == 0


def test_read_credits_outlive_other_conversations_while_a_baseline_remains() -> None:
    ledger = ConversationSavings(max_turns=3)
    matured = (("one", 300), ("two", 300), ("three", 300))
    _from_parent(ledger, "a", 0, (1, None))
    assert _from_parent(ledger, "a", 900, (2, 1), matured) == 900
    _from_parent(ledger, "b", 300, (3, None), (("other", 300),))

    assert _from_parent(ledger, "a", 900, (4, 1), matured) == 0


def test_read_credits_are_forgotten_with_the_last_turn_listing_them() -> None:
    ledger = ConversationSavings(max_turns=2)
    one, two = (("one", 300),), (("two", 300),)
    _from_parent(ledger, "a", 0, (1, None))
    assert _from_parent(ledger, "a", 300, (2, 1), one) == 300
    # Evicts turn 2, the only one listing "one"; the root stays as the parent.
    assert _from_parent(ledger, "a", 300, (3, 1), two) == 300

    assert _from_parent(ledger, "a", 300, (4, 1), one) == 300


def test_a_read_credit_stays_while_any_remembered_turn_lists_it() -> None:
    ledger = ConversationSavings(max_turns=2)
    matured = (("read", 300),)
    _from_parent(ledger, "a", 0, (1, None))

    booked = [_from_parent(ledger, "a", 300, (turn, 1), matured) for turn in range(2, 8)]

    assert booked == [300, 0, 0, 0, 0, 0]


def test_read_credits_are_bounded_by_the_remembered_turns() -> None:
    ledger = ConversationSavings(max_turns=2)
    _from_parent(ledger, "a", 0, (1, None))
    for turn in range(2, 1_002):
        assert _from_parent(ledger, "a", 300, (turn, 1), ((f"read_{turn}", 300),)) == 300

    assert list(ledger._credits) == [("a", "read_1001")]
    assert list(ledger._listings) == [("a", "read_1001")]


def test_recording_a_turn_again_releases_the_reads_it_no_longer_lists() -> None:
    ledger = ConversationSavings()
    _from_parent(ledger, "a", 300, (1, None), (("one", 300),))
    _from_parent(ledger, "a", 300, (1, None), (("two", 300),))

    assert list(ledger._credits) == [("a", "two")]


def test_turn_totals_are_bounded() -> None:
    ledger = ConversationSavings(max_turns=1)
    _from_parent(ledger, "a", 100, (1, None))
    _from_parent(ledger, "b", 100, (2, None))
    assert _from_parent(ledger, "a", 150, (3, 1)) is None


_LOG_OUTPUT = "\n".join(
    f"2026-11-27T07:{i % 60:02d}:00 INFO worker-{i % 7} step {i} completed ok" for i in range(600)
)
_EXPANDED_OUTPUT = "\n".join(
    f"src/auth/middleware_{i}.py session token login handler" for i in range(40)
)
_EXPANDED_SAMPLE = "\n".join(_EXPANDED_OUTPUT.splitlines()[:4])
_EXPANSION_QUERY = "list the auth middleware files"


def _expansion_outcome(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, *, optimize: bool, follow_up: bool = False
) -> tuple[list[Any], list[tuple[int, int]], int]:
    """Drive one real ``/v1/messages`` turn whose query proactively expands a
    tracked compression, then with ``follow_up`` a turn that only extends it.
    Return the outcomes the handler hands the funnel, the funnel's (saved,
    novel) token totals after each, and the first turn's expansion size."""
    pytest.importorskip("fastapi")
    import httpx
    from fastapi.testclient import TestClient

    from headroom.cache.compression_store import (
        detach_compression_store,
        get_compression_store,
        reset_compression_store,
    )
    from headroom.proxy.handlers.anthropic import AnthropicHandlerMixin
    from headroom.proxy.server import ProxyConfig, create_app

    # A private in-memory CCR store. The default is the developer's SQLite file,
    # and reset_compression_store() deletes every row in the store it resets, so
    # detach any store an earlier test left behind instead of resetting it.
    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    detach_compression_store()
    app = create_app(
        ProxyConfig(
            optimize=optimize,
            mode="token",
            cache_enabled=False,
            rate_limit_enabled=False,
            cost_tracking_enabled=False,
            log_requests=False,
            ccr_handle_responses=False,
            ccr_context_tracking=True,
            ccr_proactive_expansion=True,
            image_optimize=False,
        )
    )
    outcomes: list[Any] = []
    totals: list[tuple[int, int]] = []
    real_record = type(app.state.proxy)._record_request_outcome

    async def _spy(self: Any, outcome: Any, *a: Any, **kw: Any) -> None:
        outcomes.append(outcome)
        await real_record(self, outcome, *a, **kw)
        totals.append((self.metrics.tokens_saved_total, self.metrics.new_input_saved_tokens_total))

    monkeypatch.setattr(type(app.state.proxy), "_record_request_outcome", _spy, raising=True)
    counted: list[int] = []
    real_count = AnthropicHandlerMixin._proactive_expansion_tokens.__func__

    def _counting(cls: Any, messages: Any, count_text: Any) -> int:
        n = real_count(cls, messages, count_text)
        counted.append(n)
        return n

    monkeypatch.setattr(
        AnthropicHandlerMixin, "_proactive_expansion_tokens", classmethod(_counting)
    )

    async def _fake_retry(method, url, headers, body, stream=False, **kwargs):  # noqa: ANN001
        return httpx.Response(
            200,
            json={
                "id": "msg_expansion",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 20, "output_tokens": 1},
            },
        )

    def tool_turn(tid: str, command: str, content: str) -> list[dict[str, Any]]:
        return [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": tid, "name": "Bash", "input": {"command": command}}
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": tid, "content": content}],
            },
        ]

    cwd = str(tmp_path)
    try:
        with TestClient(app) as client:
            proxy = client.app.state.proxy
            hash_key = get_compression_store().store(
                _EXPANDED_OUTPUT,
                _EXPANDED_SAMPLE,
                original_item_count=40,
                compressed_item_count=4,
                tool_name="Bash",
                query_context=_EXPANSION_QUERY,
            )
            workspace_key, _ = proxy._resolve_ccr_workspace(
                SimpleNamespace(headers={"x-headroom-cwd": cwd}), {}
            )
            proxy.ccr_context_tracker.track_compression(
                hash_key=hash_key,
                turn_number=1,
                tool_name="Bash",
                original_count=40,
                compressed_count=4,
                workspace_key=workspace_key,
                query_context=_EXPANSION_QUERY,
                sample_content=_EXPANDED_SAMPLE,
            )
            proxy._retry_request = _fake_retry

            messages: list[dict[str, Any]] = [{"role": "user", "content": "run the worker"}]
            messages += tool_turn("t0", "./worker", _LOG_OUTPUT)
            messages += tool_turn(
                "t1", "ls", f"[40 items compressed to 4. Retrieve more: hash={hash_key}]"
            )
            messages += [
                {"role": "assistant", "content": "done"},
                {"role": "user", "content": _EXPANSION_QUERY},
            ]
            turns = [messages]
            if follow_up:
                turns.append(_extend(messages, "thanks"))
            for turn in turns:
                response = client.post(
                    "/v1/messages",
                    headers={
                        "x-api-key": "test-key",
                        "anthropic-version": "2023-06-01",
                        "x-headroom-cwd": cwd,
                    },
                    json={"model": "claude-sonnet-4-6", "max_tokens": 16, "messages": turn},
                )
                assert response.status_code == 200, response.text
                header = int(response.headers["x-headroom-tokens-saved"])
                assert header == outcomes[-1].tokens_saved
    finally:
        reset_compression_store()
    assert len(outcomes) == len(turns)
    assert counted and counted[0] > 0, "setup: the turn did not proactively expand"
    return outcomes, totals, counted[0]


def test_proactive_expansion_is_added_back_to_the_lineage_total(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """Expansion text is sent on one turn only and the tracker strips it, so the
    replayed prefix keeps the removal. The parent total must be taken with the
    expansion added back, or a continuation would count the same removal as new
    again. Request totals stay each request's own ``tokens_saved``."""
    (first, second), totals, expansion = _expansion_outcome(
        monkeypatch, tmp_path, optimize=True, follow_up=True
    )
    assert first.tokens_saved > 0, "setup: nothing was compressed"
    assert first.conversation_tokens_saved == first.tokens_saved
    assert first.conversation_lineage.total == first.tokens_saved + expansion
    assert second.conversation_lineage.parent_turn == first.conversation_lineage.turn
    assert second.conversation_lineage.total == first.conversation_lineage.total
    assert totals == [
        (first.tokens_saved, first.tokens_saved),
        (first.tokens_saved + second.tokens_saved, first.tokens_saved),
    ]


def test_proactive_expansion_alone_leaves_an_empty_lineage_total(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """A turn that only expands removes nothing, so the add-back must start from
    the signed wire saving, not the clamped one."""
    (outcome,), totals, _ = _expansion_outcome(monkeypatch, tmp_path, optimize=False)
    assert outcome.tokens_saved == 0
    assert outcome.conversation_lineage.total == 0
    assert totals == [(0, 0)]


def test_a_retried_turn_keeps_its_total_and_the_prefix_is_priced_as_replay() -> None:
    """A repeated compressed prefix through the real handler: every request,
    retries included, books its whole removal, and the compression that grew
    the prefix is novel once per turn that first sent it."""
    pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from headroom.proxy.server import ProxyConfig, create_app

    big = "tool output line that compresses away " * 400

    def apply(**kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(
            messages=[
                {**m, "content": "compressed"} if m.get("content") == big else m
                for m in kwargs["messages"]
            ],
            transforms_applied=["test_strip"],
            timing={},
            tokens_before=100,
            tokens_after=80,
            waste_signals=None,
        )

    reply = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "ok"}],
        "model": "claude-sonnet-4-6",
        "usage": {"input_tokens": 10, "output_tokens": 2},
    }
    app = create_app(
        ProxyConfig(
            optimize=True,
            cache_enabled=False,
            rate_limit_enabled=False,
            cost_tracking_enabled=False,
            mode="token",
        )
    )
    one = [_user(big)]
    two = _extend(one, "second")
    three = _extend(two, "third")
    booked: list[tuple[int, int]] = []
    with TestClient(app) as client:
        proxy = client.app.state.proxy
        proxy.anthropic_pipeline.apply = MagicMock(side_effect=apply)
        proxy._retry_request = AsyncMock(return_value=httpx.Response(200, json=reply))
        for messages in (one, two, two, three):
            r = client.post(
                "/v1/messages",
                json={"model": "claude-sonnet-4-6", "max_tokens": 16, "messages": messages},
            )
            assert r.status_code == 200, r.text
            booked.append(
                (proxy.metrics.tokens_saved_total, proxy.metrics.new_input_saved_tokens_total)
            )

    totals, novel = zip(*booked, strict=True)
    assert totals[0] > 1000
    assert list(totals) == [totals[0] * n for n in (1, 2, 3, 4)], booked
    assert list(novel) == [totals[0]] * 4, booked


def test_a_parent_measured_figure_never_exceeds_the_request_total() -> None:
    ledger = ConversationSavings()

    assert ledger.novel_from_parent("a", TurnLineage(1, None, 900), limit=250, otherwise=0) == 250


@pytest.mark.parametrize(
    ("removed", "steering", "fresh"),
    [
        # The steering block grows as much as the removal: no new saving.
        ((600, 630), (80, 110), [520, 0]),
        ((545, 635), (25, 115), [520, 0]),
        # Same removal, smaller block: the 90 tokens the block shrank are new.
        ((635, 635), (115, 25), [520, 90]),
    ],
)
def test_a_live_verbosity_change_is_priced_from_the_post_steering_totals(
    removed: tuple[int, int], steering: tuple[int, int], fresh: list[int]
) -> None:
    """The handler passes the lineage the net a request books, after the
    steering charge, so a change of steering level between parent and child
    moves the fresh share exactly as much as it moves the booked total."""
    ledger = ConversationSavings()
    booked = [r - s for r, s in zip(removed, steering, strict=True)]

    got = [
        ledger.novel_from_parent(
            "lineage",
            TurnLineage(turn, parent, booked[turn - 1]),
            limit=booked[turn - 1],
            otherwise=0,
        )
        for turn, parent in ((1, None), (2, 1))
    ]

    assert got == fresh


def test_a_fixed_level_offset_recovery_is_priced_from_the_post_steering_totals() -> None:
    """Level 3 throughout (115 steering tokens), a 600-token matured Read on
    three linked turns, 350 temporary tool tokens on the middle one. Bookings
    are 485, 135 and 485; only the first is new input."""
    ledger = ConversationSavings()
    matured = (("read", 600),)
    booked = [600 - 115, 600 - 350 - 115, 600 - 115]

    got = [
        ledger.novel_from_parent(
            "lineage",
            TurnLineage(turn, parent, booked[turn - 1], matured),
            limit=booked[turn - 1],
            otherwise=0,
        )
        for turn, parent in ((1, None), (2, 1), (3, 2))
    ]

    assert booked == [485, 135, 485]
    assert got == [485, 0, 0]


def test_streaming_forwards_baseline_and_lineage_to_the_outcome() -> None:
    """Every streaming path that books savings carries both the baseline and
    the lineage, so neither accounting path is dropped on a stream."""
    import inspect

    from headroom.proxy.handlers.streaming import StreamingMixin

    for name in (
        "_finalize_stream_response",
        "_stream_response",
        "_stream_response_inner",
        "_stream_response_bedrock",
    ):
        fn = getattr(StreamingMixin, name, None)
        if fn is None:
            continue
        params = inspect.signature(fn).parameters
        assert "conversation_lineage" in params, name
        assert "conversation_baseline_tokens_saved" in params, name
        src = inspect.getsource(fn)
        if "from_stream(" in src:
            assert "conversation_baseline_tokens_saved=conversation_baseline_tokens_saved" in src
