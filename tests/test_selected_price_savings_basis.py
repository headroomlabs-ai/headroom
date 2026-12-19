"""Savings must price on the same basis as the spend beside them (#3825).

Re-review findings, each reproduced before the fix:

1. Tool-schema savings ignored configured rates: with a $100/M input
   override against a $2.50/M catalog rate, removing 10,000 uncached
   tool-schema tokens booked $0.025 of tool savings in the session
   summary while the same request's spend booked at the override.
2. ``--no-cost`` history mixed context tiers: ``_selected_spend_usd``
   priced input at the long-context rate but completion tokens at the
   base output rate (300k prompt + 10k output recorded $0.15 of
   completion spend instead of $0.225 at the long output rate).
3. History mixed configured and catalog prices: compression savings
   were priced by the catalog counterfactual even for override-priced
   requests, so a model configured as free ($0/M) still showed
   positive catalog-priced savings in its uncompressed-cost baseline.

The fix resolves each request's selected price once and prices every
savings layer through it (fixed bucket rates with the spend's 50%
cache-read convention; catalog counterfactual retained for
catalog-priced requests), and shares one tier-aware catalog
output-rate selector between the cost ledger and the history
derivation.
"""

from __future__ import annotations

import pytest

from headroom.pricing.counterfactual import long_context_threshold, resolve_rates
from headroom.proxy.cost import CostTracker
from headroom.proxy.prometheus_metrics import PrometheusMetrics
from headroom.proxy.savings_tracker import SavingsTracker, _selected_spend_usd


@pytest.fixture
def catalog(monkeypatch):
    """gpt-4o at $2.50/M in, $10/M out; longy with a 272k tier."""
    import litellm

    monkeypatch.setitem(
        litellm.model_cost,
        "gpt-4o",
        {
            "litellm_provider": "openai",
            "input_cost_per_token": 2.5e-6,
            "output_cost_per_token": 1e-5,
        },
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "longy",
        {
            "litellm_provider": "openai",
            "input_cost_per_token": 2.5e-6,
            "output_cost_per_token": 15e-6,
            "input_cost_per_token_above_272k_tokens": 5e-6,
            "output_cost_per_token_above_272k_tokens": 22.5e-6,
            "cache_read_input_token_cost": 2.5e-7,
            "cache_read_input_token_cost_above_272k_tokens": 5e-7,
        },
    )
    resolve_rates.cache_clear()
    long_context_threshold.cache_clear()
    yield
    resolve_rates.cache_clear()
    long_context_threshold.cache_clear()


# --- Finding 1: tool savings at the configured rate ----------------------


def test_tool_savings_use_the_override_rate_in_the_session_summary(catalog):
    tracker = CostTracker()
    tracker.record_tokens(
        "gpt-4o",
        tokens_saved=0,
        tokens_sent=100_000,
        uncached_tokens=100_000,
        tool_schema_saved=10_000,
        pricing=(100.0, 100.0),
        pricing_override=True,
    )
    # 10k uncached schema tokens at the $100/M override, not the
    # $2.50/M catalog rate ($0.025).
    assert tracker.stats()["tool_savings_usd"] == pytest.approx(1.0)


def test_tool_savings_price_the_prefix_read_bucket_at_the_override(catalog):
    tracker = CostTracker()
    tracker.record_tokens(
        "gpt-4o",
        tokens_saved=0,
        tokens_sent=100_000,
        cache_read_tokens=100_000,
        tool_schema_saved=10_000,
        pricing=(100.0, 100.0),
        pricing_override=True,
    )
    # Warm prefix: the removed schemas would have billed as cache
    # reads at the override's 50% convention ($50/M), matching spend.
    assert tracker.stats()["tool_savings_usd"] == pytest.approx(0.5)
    assert tracker.stats()["total_input_cost_usd"] == pytest.approx(5.0)


def test_tool_savings_keep_the_catalog_counterfactual_when_catalog_priced(catalog):
    tracker = CostTracker()
    tracker.record_tokens(
        "gpt-4o",
        tokens_saved=0,
        tokens_sent=100_000,
        uncached_tokens=100_000,
        tool_schema_saved=10_000,
        pricing=(2.5, 10.0),
        pricing_override=False,
    )
    assert tracker.stats()["tool_savings_usd"] == pytest.approx(0.025)


def test_tool_savings_are_zero_for_a_free_override(catalog):
    tracker = CostTracker()
    tracker.record_tokens(
        "gpt-4o",
        tokens_saved=0,
        tokens_sent=100_000,
        uncached_tokens=100_000,
        tool_schema_saved=10_000,
        pricing=(0.0, 0.0),
        pricing_override=True,
    )
    assert tracker.stats()["tool_savings_usd"] == pytest.approx(0.0)


# --- Finding 2: one context tier for input and completion ----------------


def test_no_cost_derivation_prices_completion_at_the_long_tier(catalog):
    input_usd, _, output_usd = _selected_spend_usd(
        "longy",
        input_tokens=300_000,
        uncached_input_tokens=300_000,
        output_tokens=10_000,
        selected_pricing=(2.5, 15.0),
        pricing_override=False,
    )
    assert input_usd == pytest.approx(1.5)  # 300k x $5/M long input rate
    assert output_usd == pytest.approx(0.225)  # 10k x $22.50/M long output rate


def test_no_cost_derivation_keeps_the_base_tier_below_the_threshold(catalog):
    _, _, output_usd = _selected_spend_usd(
        "longy",
        input_tokens=100_000,
        uncached_input_tokens=100_000,
        output_tokens=10_000,
        selected_pricing=(2.5, 15.0),
        pricing_override=False,
    )
    assert output_usd == pytest.approx(0.15)  # 10k x $15/M base output rate


def test_explicit_zero_long_output_rate_books_zero(catalog):
    import litellm

    litellm.model_cost["longy"]["output_cost_per_token_above_272k_tokens"] = 0.0
    _, _, output_usd = _selected_spend_usd(
        "longy",
        input_tokens=300_000,
        uncached_input_tokens=300_000,
        output_tokens=10_000,
        selected_pricing=(2.5, 15.0),
        pricing_override=False,
    )
    # An explicit $0 long rate is a price, not a missing rate: no base
    # rate and no fallback may stand in for it.
    assert output_usd == pytest.approx(0.0)


def test_ledger_and_history_share_the_output_rate_selector(catalog):
    tracker = CostTracker()
    assert tracker._get_output_price("longy", long_context=True) == pytest.approx(22.5e-6)
    assert tracker._get_output_price("longy") == pytest.approx(15e-6)


def test_no_cost_history_records_long_tier_completion_spend(catalog, tmp_path):
    savings = SavingsTracker(path=str(tmp_path / "savings.json"), stateless=True)
    savings.record_request(
        model="longy",
        input_tokens=300_000,
        tokens_saved=0,
        uncached_input_tokens=300_000,
        output_tokens=10_000,
        selected_pricing=(2.5, 15.0),
        pricing_override=False,
    )
    lifetime = savings._state["lifetime"]
    assert lifetime["total_input_cost_usd"] == pytest.approx(1.5)
    assert lifetime["total_output_cost_usd"] == pytest.approx(0.225)
    (bucket,) = savings._build_rollup(savings._state["history"], "day")
    assert bucket["total_output_cost_usd_delta"] == pytest.approx(0.225)


# --- Finding 3: history savings on the selected price basis --------------


async def _record_via_metrics(tmp_path, **overrides):
    savings = SavingsTracker(path=str(tmp_path / "savings.json"), stateless=True)
    metrics = PrometheusMetrics(savings_tracker=savings, stateless=True)
    request = {
        "provider": "openai",
        "model": "gpt-4o",
        "input_tokens": 100_000,
        "output_tokens": 0,
        "tokens_saved": 10_000,
        "latency_ms": 1,
        "uncached_input_tokens": 100_000,
    }
    request.update(overrides)
    await metrics.record_request(**request)
    return savings._state["lifetime"]


@pytest.mark.asyncio
async def test_history_baseline_is_zero_for_a_free_override(catalog, tmp_path):
    lifetime = await _record_via_metrics(
        tmp_path, selected_pricing=(0.0, 0.0), pricing_override=True
    )
    assert lifetime["total_input_cost_usd"] == pytest.approx(0.0)
    # No catalog-priced savings may leak into the baseline of a model
    # configured as free.
    assert lifetime["compression_savings_usd"] == pytest.approx(0.0)
    assert lifetime["compression_savings_list_usd"] == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_history_savings_use_a_nonzero_override(catalog, tmp_path):
    lifetime = await _record_via_metrics(
        tmp_path, selected_pricing=(100.0, 100.0), pricing_override=True
    )
    assert lifetime["total_input_cost_usd"] == pytest.approx(10.0)
    assert lifetime["compression_savings_usd"] == pytest.approx(1.0)
    # Spend + savings reconstruct the uncompressed cost at one rate:
    # 110k tokens x $100/M.
    baseline = lifetime["total_input_cost_usd"] + lifetime["compression_savings_usd"]
    assert baseline == pytest.approx(11.0)


@pytest.mark.asyncio
async def test_history_tool_savings_use_the_override_read_bucket(catalog, tmp_path):
    lifetime = await _record_via_metrics(
        tmp_path,
        tokens_saved=0,
        tool_search_saved=10_000,
        uncached_input_tokens=0,
        cache_read_tokens=100_000,
        selected_pricing=(100.0, 100.0),
        pricing_override=True,
    )
    # Prefix schemas on a warm turn: cache reads at the override's
    # 50% convention, the same bucket spend used.
    assert lifetime["tool_schema_savings_usd"] == pytest.approx(0.5)
    assert lifetime["total_input_cost_usd"] == pytest.approx(5.0)


@pytest.mark.asyncio
async def test_history_keeps_catalog_savings_for_catalog_priced_requests(catalog, tmp_path):
    lifetime = await _record_via_metrics(
        tmp_path, selected_pricing=(2.5, 10.0), pricing_override=False
    )
    assert lifetime["compression_savings_usd"] == pytest.approx(0.025)


@pytest.mark.asyncio
async def test_history_uses_the_provider_price_when_the_catalog_lacks_the_model(catalog, tmp_path):
    lifetime = await _record_via_metrics(
        tmp_path,
        model="zz-private-model-3825",
        selected_pricing=(4.0, 8.0),
        pricing_override=False,
    )
    assert lifetime["total_input_cost_usd"] == pytest.approx(0.4)
    assert lifetime["compression_savings_usd"] == pytest.approx(0.04)


@pytest.mark.asyncio
async def test_history_output_shaping_uses_the_selected_output_rate(catalog, tmp_path):
    lifetime = await _record_via_metrics(
        tmp_path,
        output_tokens_saved=1_000,
        selected_pricing=(100.0, 200.0),
        pricing_override=True,
    )
    # 1k shaped-away output tokens at the $200/M override, not the
    # $10/M catalog output rate ($0.01).
    assert lifetime["output_savings_usd"] == pytest.approx(0.2)


def test_guessed_price_keeps_the_labelled_fallback_counterfactual(catalog):
    """The unknown-model default is a guess, not a selection.

    Spend books it stamped estimated; tool savings keep the fallback
    counterfactual (family cache ratios) the savings tracker and the
    ledger share, instead of pricing at the guess as if it were exact.
    """
    from headroom.pricing.counterfactual import BASIS_FALLBACK_PROVIDER_RATIO
    from headroom.proxy.budget_basis_policy import PRICE_BASIS_ESTIMATED

    tracker = CostTracker()
    tracker.record_tokens(
        "claude-not-yet-in-catalog-9",
        tokens_saved=0,
        tokens_sent=150_500,
        cache_read_tokens=150_000,
        uncached_tokens=500,
        tool_schema_saved=100_000,
        pricing=(3.0, 10.0),
        price_basis=PRICE_BASIS_ESTIMATED,
    )
    stats = tracker.stats()
    # 100k prefix tokens at the $3/M fallback and Claude's 0.1x read ratio.
    assert stats["tool_savings_usd"] == pytest.approx(0.03)
    assert stats["tool_savings_basis"] == BASIS_FALLBACK_PROVIDER_RATIO


def test_record_request_without_a_priced_breakdown_uses_the_override(catalog, tmp_path):
    savings = SavingsTracker(path=str(tmp_path / "savings.json"), stateless=True)
    savings.record_request(
        model="gpt-4o",
        input_tokens=100_000,
        tokens_saved=10_000,
        uncached_input_tokens=100_000,
        selected_pricing=(100.0, 100.0),
        pricing_override=True,
    )
    lifetime = savings._state["lifetime"]
    assert lifetime["total_input_cost_usd"] == pytest.approx(10.0)
    assert lifetime["compression_savings_usd"] == pytest.approx(1.0)
