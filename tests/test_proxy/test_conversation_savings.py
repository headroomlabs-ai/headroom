"""Compression is priced as fresh input once per conversation, not once per turn.

OpenAI's ``/v1/responses`` re-sends the whole transcript every turn and the
router recompresses all of it, so a turn's ``tokens_saved`` is the running
total for the conversation. Summing that across turns counts every removed
token again on every remaining turn. Anthropic's ``/v1/messages`` has the same
shape: the client re-sends the raw transcript and the frozen prefix replays its
compressed form.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from headroom.proxy.conversation_savings import (
    ConversationSavings,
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
