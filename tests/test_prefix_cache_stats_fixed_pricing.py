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
