"""Compression from an earlier turn is priced by what the cache did this turn.

A token removed on turn 1 is fresh input once. Every later request is still
that much smaller, so the token totals count it each turn, but it would have
sat in the cached prefix: the saving is a cache read while the cache is warm
and a re-write when it is cold. Pricing every turn as fresh input is what made
the ledger read 20-30x above the bill (#5092).
"""

from __future__ import annotations

import os
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from headroom.proxy.conversation_savings import reset_conversation_savings  # noqa: E402
from headroom.proxy.cost import CostTracker  # noqa: E402
from headroom.proxy.outcome import RequestOutcome, emit_request_outcome  # noqa: E402
from headroom.proxy.savings_tracker import estimate_request_savings_usd  # noqa: E402
from headroom.savings_ledger import _price_event  # noqa: E402

MODEL = "claude-sonnet-4-6"
WARM = {"cache_read_tokens": 120_000, "cache_write_1h_tokens": 1_500, "uncached_input_tokens": 3}
COLD = {"cache_write_1h_tokens": 121_500, "uncached_input_tokens": 3}


@pytest.fixture(autouse=True)
def _clean() -> Any:
    reset_conversation_savings()
    yield
    reset_conversation_savings()


def _usd(replayed: int, novel: int = 0, **mix: int) -> float:
    priced = estimate_request_savings_usd(
        MODEL,
        compression_tokens_saved=novel + replayed,
        replayed_tokens_saved=replayed,
        cache_write_tokens=mix.get("cache_write_1h_tokens", 0),
        provider="anthropic",
        **mix,
    )
    return float(priced["compression"])


def test_a_warm_turn_prices_replayed_tokens_as_cache_reads() -> None:
    fresh = _usd(0, novel=1_000, **WARM)
    replayed = _usd(1_000, **WARM)
    assert 0 < replayed < fresh / 10


def test_a_cold_turn_prices_replayed_tokens_as_the_re_write() -> None:
    """The cache expired, so the prefix is written again at the write rate."""
    assert _usd(1_000, **COLD) == pytest.approx(_usd(0, novel=1_000, **COLD))


def test_replay_larger_than_the_reads_is_still_priced_as_reads() -> None:
    """Had the removed content stayed, the request would have read it from
    cache too: the reads it did report are not a cap on it."""
    small = {"cache_read_tokens": 20_000, "cache_write_1h_tokens": 2_000}
    assert _usd(50_000, **small) == pytest.approx(50 * _usd(1_000, **small))


def test_no_cache_breakdown_earns_nothing_for_replayed_tokens() -> None:
    assert _usd(1_000) == 0.0


def test_the_list_figure_still_covers_every_removed_token() -> None:
    def list_usd(replayed: int) -> float:
        priced = estimate_request_savings_usd(
            MODEL,
            compression_tokens_saved=1_000,
            replayed_tokens_saved=replayed,
            provider="anthropic",
            **WARM,
        )
        return float(priced["compression_list"])

    assert list_usd(1_000) == pytest.approx(list_usd(0))


def test_the_ledger_prices_a_replayed_share_the_same_way() -> None:
    event = {
        "saved": 1_000,
        "saved_replayed": 1_000,
        "model": MODEL,
        "provider": "anthropic",
        "cache": {"cr": 120_000, "cw1h": 1_500, "un": 3},
    }
    priced = _price_event(event)
    assert priced is not None
    effective, list_usd, _basis = priced
    assert effective == pytest.approx(_usd(1_000, **WARM))
    assert list_usd > effective


def test_the_cost_tracker_prices_a_replayed_share_as_reads() -> None:
    def saved_usd(**kwargs: int) -> float:
        tracker = CostTracker()
        tracker.record_tokens(MODEL, 1_000, 121_503, 120_000, 1_500, 0, 1_500, 3, **kwargs)
        return float(tracker.stats()["cache_aware_savings_usd"])

    assert 0 < saved_usd(replayed_saved=1_000) < saved_usd() / 10


@pytest.mark.asyncio
async def test_the_funnel_counts_every_turn_and_marks_the_replayed_share() -> None:
    """Each request really is that much smaller, so tokens count per turn.
    Only the share an earlier turn already removed changes how it is priced."""
    handler = MagicMock()
    handler.metrics.record_request = AsyncMock()
    handler.logger = None

    def outcome(total: int) -> RequestOutcome:
        return RequestOutcome(
            request_id="r",
            provider="anthropic",
            model=MODEL,
            original_tokens=10_000,
            optimized_tokens=10_000 - total,
            output_tokens=5,
            tokens_saved=total,
            attempted_input_tokens=10_000,
            conversation_key="conv",
            conversation_tokens_saved=total,
        )

    await emit_request_outcome(handler, outcome(2_800))
    await emit_request_outcome(handler, outcome(3_000))

    first, second = (c.kwargs for c in handler.metrics.record_request.await_args_list)
    assert (first["tokens_saved"], first["replayed_tokens_saved"]) == (2_800, 0)
    assert (second["tokens_saved"], second["replayed_tokens_saved"]) == (3_000, 2_800)
    assert handler.cost_tracker.record_tokens.call_args_list[1].kwargs["replayed_saved"] == 2_800


@pytest.mark.asyncio
async def test_a_turn_carrying_deferred_savings_books_the_standing_removal_once() -> None:
    """A Responses WebSocket turn can carry an earlier, usage-less frame's
    savings too, so its wire figure is twice the running total."""
    handler = MagicMock()
    handler.metrics.record_request = AsyncMock()
    handler.logger = None

    def outcome(wire: int) -> RequestOutcome:
        return RequestOutcome(
            request_id="r",
            provider="openai",
            model="gpt-6-astra",
            original_tokens=10_000,
            optimized_tokens=7_200,
            output_tokens=5,
            tokens_saved=wire,
            attempted_input_tokens=10_000,
            conversation_key="ws",
            conversation_tokens_saved=2_800,
        )

    await emit_request_outcome(handler, outcome(2_800))
    await emit_request_outcome(handler, outcome(5_600))

    second = handler.metrics.record_request.await_args_list[1].kwargs
    assert (second["tokens_saved"], second["replayed_tokens_saved"]) == (2_800, 2_800)
