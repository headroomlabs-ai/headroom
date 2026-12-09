"""Prefix-cache savings must use the fixed rate's own cache convention.

#3825 re-review: ``build_prefix_cache_stats`` paired the selected model's
list price -- the FIXED rate for an overridden model -- with cache ratios
from the catalog (``resolve_rates``). GPT-5's native 90% read discount was
applied to a $100/M override, reporting $9 saved on 100k cache reads, while
the ledger books fixed-rate reads at 50% ($5 saved). The summary now pairs
the fixed price with the booking convention (reads 0.5x, writes 1.0x);
catalog-priced models keep their native ratios.
"""

from __future__ import annotations

import asyncio

import pytest

from headroom.proxy.cost import CostTracker, build_prefix_cache_stats
from headroom.proxy.prometheus_metrics import PrometheusMetrics


def test_fixed_rate_cache_savings_use_booking_convention():
    metrics = PrometheusMetrics()
    asyncio.run(
        metrics.record_request(
            provider="openai",
            model="gpt-5",
            input_tokens=100_000,
            output_tokens=0,
            tokens_saved=0,
            latency_ms=1.0,
            cache_read_tokens=100_000,
        )
    )

    tracker = CostTracker()
    tracker.record_tokens(
        "gpt-5",
        tokens_saved=0,
        tokens_sent=100_000,
        cache_read_tokens=100_000,
        output_tokens=0,
        pricing=(100.0, 200.0),
        pricing_override=True,
    )

    stats = build_prefix_cache_stats(metrics, tracker)
    row = stats["by_provider"]["openai"]
    # 100k reads at the fixed $100/M list price, 50% read convention: $5
    # saved -- not the $9 the catalog's 90% GPT-5 discount would claim.
    assert row["savings_usd"] == pytest.approx(5.0)
    assert row["read_discount"] == "50%"
    assert row["cache_pricing_source"] == "provider_resolved"


def _two_model_stats(*, fixed_first: bool):
    """100k fixed-price GPT-5 cache reads + a smaller catalog GPT-4o request.

    The GPT-5 request wins on volume either way; only the insertion order
    differs, so the fixed-price status must follow the winner, not
    whichever model the tracker happened to iterate last.
    """
    metrics = PrometheusMetrics()
    tracker = CostTracker()

    def _record(model: str) -> None:
        reads = 100_000 if model == "gpt-5" else 0
        sent = 100_000 if model == "gpt-5" else 1_000
        asyncio.run(
            metrics.record_request(
                provider="openai",
                model=model,
                input_tokens=sent,
                output_tokens=0,
                tokens_saved=0,
                latency_ms=1.0,
                cache_read_tokens=reads,
            )
        )
        if model == "gpt-5":
            tracker.record_tokens(
                "gpt-5",
                tokens_saved=0,
                tokens_sent=100_000,
                cache_read_tokens=100_000,
                output_tokens=0,
                pricing=(100.0, 200.0),
                pricing_override=True,
            )
        else:
            tracker.record_tokens(
                "gpt-4o",
                tokens_saved=0,
                tokens_sent=1_000,
                cache_read_tokens=0,
                output_tokens=0,
            )

    first, second = ("gpt-5", "gpt-4o") if fixed_first else ("gpt-4o", "gpt-5")
    _record(first)
    _record(second)
    return build_prefix_cache_stats(metrics, tracker)["by_provider"]["openai"]


def test_fixed_winner_with_catalog_model_recorded_last():
    # GPT-4o is iterated last, so the old code checked ITS pricing and
    # applied the catalog's 90% GPT-5 discount: $9 saved instead of $5.
    row = _two_model_stats(fixed_first=True)
    assert row["savings_usd"] == pytest.approx(5.0)
    assert row["read_discount"] == "50%"
    assert row["cache_pricing_source"] == "provider_resolved"


def test_fixed_winner_with_catalog_model_recorded_first():
    # Same traffic, opposite insertion order: the answer must not change.
    row = _two_model_stats(fixed_first=False)
    assert row["savings_usd"] == pytest.approx(5.0)
    assert row["read_discount"] == "50%"
    assert row["cache_pricing_source"] == "provider_resolved"
