"""Compression from an earlier turn is priced by what the cache did this turn.

A token removed on turn 1 is fresh input once. Every later request is still
that much smaller, so the token totals count it each turn, but it would have
sat in the cached prefix: the saving is a cache read while the cache is warm
and a re-write when it is cold. Pricing every turn as fresh input is what made
the ledger read 20-30x above the bill (#5092).
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from headroom.pricing.counterfactual import long_context_threshold, resolve_rates  # noqa: E402
from headroom.proxy.conversation_savings import reset_conversation_savings  # noqa: E402
from headroom.proxy.cost import CostTracker  # noqa: E402
from headroom.proxy.outcome import BilledCallUsage, RequestOutcome, emit_request_outcome  # noqa: E402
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


def test_replay_is_read_from_cache_as_often_as_the_request_was() -> None:
    """Only the head of the prompt was still cached (a quarter of it), so a
    quarter of the replayed share is a read and the rest is the re-write."""
    partial = {"cache_read_tokens": 30_000, "cache_write_1h_tokens": 90_000}
    warm = {"cache_read_tokens": 120_000}
    cold = {"cache_write_1h_tokens": 120_000}
    expected = 0.25 * _usd(1_000, **warm) + 0.75 * _usd(1_000, **cold)
    assert _usd(1_000, **partial) == pytest.approx(expected)


def test_the_reads_a_request_reported_do_not_cap_the_replayed_share() -> None:
    small = {"cache_read_tokens": 20_000}
    assert _usd(50_000, **small) == pytest.approx(50 * _usd(1_000, **small))


def test_a_ledger_event_with_no_breakdown_does_not_fall_back_to_list(tmp_path: Any) -> None:
    """With no cache breakdown the replayed share earns nothing, and the
    reader must not credit its list price instead."""
    from headroom.savings_ledger import aggregate_savings, record_savings_event

    path = tmp_path / "ledger.jsonl"
    for replayed in (0, 750):
        record_savings_event(
            tokens_before=11_000,
            tokens_after=10_000,
            model=MODEL,
            source="proxy",
            saved_replayed=replayed,
            path=path,
        )
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[1]["cost_effective_usd"] == pytest.approx(rows[0]["cost_usd"] / 4, abs=1e-6)
    assert aggregate_savings(path=path).lifetime["cost_effective_usd"] == pytest.approx(
        rows[0]["cost_usd"] * 1.25, abs=1e-6
    )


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


# A request that compression kept under the long-context threshold: 195k read
# from cache, 3k removed for the first time, 4k removed on earlier turns. The
# uncompressed prompt is 202k, so on a model whose rates double above 200k the
# removed tokens are worth 3k x $6/M + 4k x $0.60/M. The catalog is live
# third-party data, so the model is synthetic.
TIER_MODEL = "tier-test-model"
TIER_SAVINGS_USD = 0.0789


@pytest.fixture
def tier_model(monkeypatch: pytest.MonkeyPatch) -> Any:
    row = {
        "input_cost_per_token": 3e-6,
        "input_cost_per_token_above_200k_tokens": 6e-6,
        "cache_read_input_token_cost": 0.3e-6,
        "cache_read_input_token_cost_above_200k_tokens": 0.6e-6,
        "output_cost_per_token": 15e-6,
        "output_cost_per_token_above_200k_tokens": 22.5e-6,
        "cache_creation_input_token_cost_above_200k_tokens": 7.5e-6,
        "litellm_provider": "anthropic",
    }
    monkeypatch.setattr(
        "headroom.pricing.counterfactual._litellm",
        lambda: SimpleNamespace(model_cost={TIER_MODEL: row}),
    )
    monkeypatch.setattr(
        "headroom.pricing.litellm_pricing.resolve_litellm_model", lambda model: model
    )
    monkeypatch.setattr(
        "headroom.proxy.savings_tracker._get_litellm_module",
        lambda: SimpleNamespace(model_cost={TIER_MODEL: row}),
    )
    resolve_rates.cache_clear()
    long_context_threshold.cache_clear()
    yield TIER_MODEL
    resolve_rates.cache_clear()
    long_context_threshold.cache_clear()


def test_the_ledger_values_removed_tokens_at_the_tier_they_avoided(
    tier_model: str, tmp_path: Any
) -> None:
    from headroom.savings_ledger import aggregate_savings, record_savings_event

    path = tmp_path / "ledger.jsonl"
    record_savings_event(
        tokens_before=202_000,
        tokens_after=195_000,
        model=tier_model,
        source="proxy",
        saved_replayed=4_000,
        cache_read_tokens=195_000,
        provider="anthropic",
        path=path,
    )
    reported = aggregate_savings(path=path).lifetime["cost_effective_usd"]
    assert reported == pytest.approx(TIER_SAVINGS_USD, abs=1e-6)


def test_a_folded_model_values_removed_tokens_at_the_tier_they_avoided(
    tier_model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Models past the tracked-model cap are priced when recorded, not when
    read. Their spend stays at the tier the request was billed in."""
    monkeypatch.setattr("headroom.proxy.persistent_metrics.MAX_TRACKED_MODELS", 0)
    tracker = CostTracker()
    tracker.record_tokens(tier_model, 7_000, 195_000, 195_000, replayed_saved=4_000)

    stats = tracker.stats()
    assert stats["cache_aware_savings_usd"] == pytest.approx(TIER_SAVINGS_USD, abs=1e-4)
    assert stats["total_input_cost_usd"] == pytest.approx(195_000 * 0.3e-6, abs=1e-4)


@pytest.mark.asyncio
async def test_lifetime_uses_priced_replays_and_per_call_cache_discounts(tier_model):
    from headroom.proxy.prometheus_metrics import PrometheusMetrics

    metrics = PrometheusMetrics(stateless=True)
    await metrics.record_request(
        "anthropic",
        tier_model,
        195_000,
        0,
        7_000,
        1.0,
        cache_read_tokens=195_000,
        replayed_tokens_saved=4_000,
    )
    lifetime = metrics.savings_tracker.lifetime_response()["cost"]
    assert lifetime["compression_savings_usd"] == pytest.approx(0.0789)

    calls = (BilledCallUsage(100_000, 5, 0, 0, 0, 0), BilledCallUsage(210_000, 5, 210_000, 0, 0, 0))
    await metrics.record_request(
        "anthropic",
        tier_model,
        310_000,
        10,
        0,
        1.0,
        cache_read_tokens=210_000,
        uncached_input_tokens=100_000,
        billed_calls=calls,
    )
    lifetime = metrics.savings_tracker.lifetime_response()["cost"]
    assert lifetime["cache_savings_usd"] == pytest.approx(195_000 * 2.7e-6 + 1.134)


def test_tool_deferral_uses_first_call_cache_mix(tier_model, tmp_path):
    from headroom.savings_ledger import aggregate_savings, record_savings_event

    path = tmp_path / "ledger.jsonl"
    calls = (
        BilledCallUsage(100_000, 10, 100_000, 0, 0, 0),
        BilledCallUsage(210_000, 10, 0, 210_000, 210_000, 0),
    )
    tracker = CostTracker()
    tracker.record_tokens(
        tier_model,
        0,
        310_000,
        100_000,
        tool_schema_saved=1_000,
        provider="anthropic",
        billed_calls=calls,
    )
    assert tracker._tool_savings_usd_by_model[tier_model] == pytest.approx(0.0003)
    assert estimate_request_savings_usd(
        tier_model, tool_schema_tokens_saved=1_000, billed_calls=calls, provider="anthropic"
    )["tool_schema"] == pytest.approx(0.0003)
    record_savings_event(
        tokens_before=101_000,
        tokens_after=100_000,
        model=tier_model,
        source="proxy",
        provider="anthropic",
        cache_read_tokens=100_000,
        cache_write_tokens=210_000,
        saved_tool_schema=1_000,
        largest_call_tokens=210_000,
        first_call_tokens=100_000,
        first_call_mix={"cr": 100_000},
        path=path,
    )
    assert aggregate_savings(path=path).lifetime["cost_effective_usd"] == pytest.approx(0.0003)


def test_ledger_prices_the_first_calls_avoided_input_and_output_premium(tier_model, tmp_path):
    from headroom.savings_ledger import aggregate_savings, record_savings_event

    path = tmp_path / "ledger.jsonl"
    record_savings_event(
        tokens_before=202_000,
        tokens_after=195_000,
        model=tier_model,
        source="proxy",
        provider="anthropic",
        uncached_input_tokens=393_000,
        largest_call_tokens=198_000,
        first_call_tokens=195_000,
        first_call_mix={"un": 195_000},
        first_call_output_tokens=1_000,
        path=path,
    )
    assert aggregate_savings(path=path).lifetime["cost_effective_usd"] == pytest.approx(0.6345)


@pytest.mark.parametrize(
    ("local", "calls", "expected"),
    [
        (195_000, (), 0.6345),
        (195_000, (0, 195_000), 0.021),
        (210_000, (100_000, 110_000), 0.042),
    ],
)
def test_ledger_tier_matches_tracker_with_missing_usage_or_local_tier(
    tier_model, tmp_path, local, calls, expected
):
    from headroom.savings_ledger import aggregate_savings, record_savings_event

    path = tmp_path / "ledger.jsonl"
    record_savings_event(
        tokens_before=local + 7000,
        tokens_after=local,
        model=tier_model,
        source="proxy",
        provider="anthropic",
        uncached_input_tokens=sum(calls),
        largest_call_tokens=max(calls, default=0),
        first_call_tokens=calls[0] if calls else 0,
        first_call_mix={"un": calls[0]} if calls else None,
        first_call_output_tokens=0 if calls else 1000,
        path=path,
    )
    assert aggregate_savings(path=path).lifetime["cost_effective_usd"] == pytest.approx(expected)
