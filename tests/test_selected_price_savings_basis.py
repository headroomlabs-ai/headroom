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

Second re-review findings, each reproduced before the fix:

4. The durable CLI ledger never received the selected price: with a
   free private-model override, 100,000 uncached input tokens and
   10,000 deferred schema tokens, the session and history reported
   $0 while ``record_savings_event`` persisted $0.03 effective and
   list savings at the fallback rate.
5. With no catalog rate and no provider price resolver, history
   priced completion tokens at its own $15/M output fallback while
   the cost ledger booked the generic $10/M: 1,000 uncached input
   and 1,000 output tokens recorded $0.003/$0.015 without the cost
   tracker and $0.003/$0.010 with it.

The fix carries the selected rates and their estimated-price
provenance into both ledger figures (older events keep their
pricing), and derives one generic fallback selection in history
when no price source knows the model.

Third re-review finding, reproduced before the fix:

6. ``build_prefix_cache_stats`` discarded a zero-price selection:
   100,000 cache reads on gpt-5 configured at $0/$0 per million plus
   1,000 uncached gpt-4o tokens at $100/$200 reported $5 saved
   although every read was free and total spend was $0.10. The
   highest-volume model was skipped by a truthiness check on its
   zero list price, so the reads priced at gpt-4o's rate.

The fix treats an explicit $0 list price as a selection (``is not
None``) and labels the fixed-selection pricing source even at $0.
"""

from __future__ import annotations

import pytest

from headroom import savings_ledger
from headroom.pricing.counterfactual import long_context_threshold, resolve_rates
from headroom.proxy.cost import CostTracker
from headroom.proxy.prometheus_metrics import PrometheusMetrics
from headroom.proxy.savings_tracker import (
    SavingsTracker,
    _selected_spend_usd,
    estimate_request_savings_usd,
)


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


# --- Finding 4: the durable CLI ledger prices at the selected price ------


def _read_ledger_events(path):
    import json

    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


async def _record_via_metrics_with_ledger(tmp_path, monkeypatch, **overrides):
    """One request through session history AND the durable CLI ledger."""
    ledger_path = tmp_path / "savings_events.jsonl"
    monkeypatch.setenv("HEADROOM_SAVINGS_EVENTS_PATH", str(ledger_path))
    savings = SavingsTracker(path=str(tmp_path / "savings.json"), stateless=False)
    metrics = PrometheusMetrics(savings_tracker=savings, stateless=False)
    request = {
        "provider": "openai",
        "model": "zz-private-model-3825",
        "input_tokens": 100_000,
        "output_tokens": 0,
        "tokens_saved": 0,
        "tool_search_saved": 10_000,
        "latency_ms": 1,
        "uncached_input_tokens": 100_000,
    }
    request.update(overrides)
    await metrics.record_request(**request)
    return savings._state["lifetime"], savings_ledger.aggregate_savings(ledger_path), ledger_path


@pytest.mark.asyncio
async def test_cli_aggregate_is_zero_for_a_free_override(catalog, tmp_path, monkeypatch):
    lifetime, report, ledger_path = await _record_via_metrics_with_ledger(
        tmp_path, monkeypatch, selected_pricing=(0.0, 0.0), pricing_override=True
    )
    # Session history: spend and savings both $0 at the free override.
    assert lifetime["total_input_cost_usd"] == pytest.approx(0.0)
    assert lifetime["tool_schema_savings_usd"] == pytest.approx(0.0)
    # The CLI aggregate reads the same request as $0 in BOTH figures;
    # it used to persist $0.03 at the fallback rate the catalog lacks.
    assert report.lifetime["cost_effective_usd"] == pytest.approx(0.0)
    assert report.lifetime["cost_usd"] == pytest.approx(0.0)
    assert report.lifetime["basis"] == "selected"
    (event,) = _read_ledger_events(ledger_path)
    assert event["sel"] == [0.0, 0.0]
    assert event["sel_ovr"] is True
    assert "sel_est" not in event


@pytest.mark.asyncio
async def test_cli_aggregate_uses_a_nonzero_override(catalog, tmp_path, monkeypatch):
    lifetime, report, _ = await _record_via_metrics_with_ledger(
        tmp_path,
        monkeypatch,
        tokens_saved=10_000,
        selected_pricing=(100.0, 100.0),
        pricing_override=True,
    )
    # History: 100k forwarded at $100/M; both savings layers at $100/M
    # (the compression total folds the tool layer in, as recorded).
    assert lifetime["total_input_cost_usd"] == pytest.approx(10.0)
    assert lifetime["compression_savings_usd"] == pytest.approx(2.0)
    assert lifetime["tool_schema_savings_usd"] == pytest.approx(1.0)
    # CLI aggregate: the same $2.00, effective and list, at the override
    # (the fallback rate would have reported $0.06).
    assert report.lifetime["cost_effective_usd"] == pytest.approx(2.0)
    assert report.lifetime["cost_usd"] == pytest.approx(2.0)
    assert report.lifetime["basis"] == "selected"


def test_ledger_prices_both_figures_at_the_selected_price(catalog, tmp_path):
    path = str(tmp_path / "savings_events.jsonl")
    assert savings_ledger.record_savings_event(
        tokens_before=110_000,
        tokens_after=100_000,
        model="zz-private-model-3825",
        source="proxy",
        saved_compression=0,
        saved_tool_schema=10_000,
        uncached_input_tokens=100_000,
        provider="openai",
        selected_pricing=(100.0, 100.0),
        pricing_override=True,
        path=path,
    )
    (event,) = _read_ledger_events(path)
    assert event["cost_effective_usd"] == pytest.approx(1.0)
    assert event["cost_usd"] == pytest.approx(1.0)
    assert event["basis"] == "selected"
    assert event["sel"] == [100.0, 100.0]


def test_ledger_uses_the_provider_price_when_the_catalog_lacks_the_model(catalog, tmp_path):
    path = str(tmp_path / "savings_events.jsonl")
    assert savings_ledger.record_savings_event(
        tokens_before=110_000,
        tokens_after=100_000,
        model="zz-private-model-3825",
        source="proxy",
        saved_compression=10_000,
        saved_tool_schema=0,
        uncached_input_tokens=100_000,
        provider="openai",
        selected_pricing=(4.0, 8.0),
        pricing_override=False,
        path=path,
    )
    (event,) = _read_ledger_events(path)
    assert event["cost_effective_usd"] == pytest.approx(0.04)
    assert event["cost_usd"] == pytest.approx(0.04)


def test_ledger_keeps_the_catalog_when_the_catalog_prices_the_model(catalog, tmp_path):
    path = str(tmp_path / "savings_events.jsonl")
    assert savings_ledger.record_savings_event(
        tokens_before=110_000,
        tokens_after=100_000,
        model="gpt-4o",
        source="proxy",
        saved_compression=0,
        saved_tool_schema=10_000,
        uncached_input_tokens=100_000,
        provider="openai",
        # A provider-resolved price that is NOT an override: the
        # catalog row keeps its native counterfactual ($2.50/M).
        selected_pricing=(100.0, 100.0),
        pricing_override=False,
        path=path,
    )
    (event,) = _read_ledger_events(path)
    assert event["cost_effective_usd"] == pytest.approx(0.025)
    assert event["cost_usd"] == pytest.approx(0.025)


def test_ledger_keeps_the_fallback_counterfactual_for_a_guessed_price(catalog, tmp_path):
    path = str(tmp_path / "savings_events.jsonl")
    assert savings_ledger.record_savings_event(
        tokens_before=250_500,
        tokens_after=150_500,
        model="claude-not-yet-in-catalog-9",
        source="proxy",
        saved_compression=0,
        saved_tool_schema=100_000,
        cache_read_tokens=150_000,
        uncached_input_tokens=500,
        provider="anthropic",
        selected_pricing=(3.0, 10.0),
        pricing_override=False,
        selected_price_estimated=True,
        path=path,
    )
    (event,) = _read_ledger_events(path)
    # The guess is provenance, not a selection: 100k prefix tokens at
    # the $3/M fallback and Claude's 0.1x read ratio, exactly as the
    # session books it -- not the guess's 50% read convention ($0.15).
    assert event["cost_effective_usd"] == pytest.approx(0.03)
    assert event["basis"] == "fallback+provider-ratio"
    assert event["sel"] == [3.0, 10.0]
    assert event["sel_est"] is True


def test_ledger_prices_a_selected_price_without_a_cache_mix(catalog, tmp_path):
    path = str(tmp_path / "savings_events.jsonl")
    assert savings_ledger.record_savings_event(
        tokens_before=110_000,
        tokens_after=100_000,
        model="zz-private-model-3825",
        source="proxy",
        saved_compression=10_000,
        saved_tool_schema=0,
        selected_pricing=(0.0, 0.0),
        pricing_override=True,
        path=path,
    )
    (event,) = _read_ledger_events(path)
    assert event["cost_usd"] == pytest.approx(0.0)
    assert event["cost_effective_usd"] == pytest.approx(0.0)


def test_older_ledger_events_keep_their_pricing(catalog, tmp_path):
    import json
    from datetime import datetime, timezone

    path = tmp_path / "savings_events.jsonl"
    # An event as the pre-fix writer persisted it: no selection fields,
    # fallback-priced dollars already on disk.
    old_event = {
        "v": 2,
        "ts": datetime.now(timezone.utc).isoformat(),
        "before": 110_000,
        "after": 100_000,
        "saved": 10_000,
        "cost_usd": 0.03,
        "model": "zz-private-model-3825",
        "client": "proxy",
        "source": "proxy",
        "pid": 1,
        "saved_tool_schema": 10_000,
        "cache": {"un": 100_000},
        "provider": "openai",
        "cost_effective_usd": 0.03,
        "basis": "list",
    }
    path.write_text(json.dumps(old_event) + "\n", encoding="utf-8")
    # Re-deriving the old event still prices it the old way.
    priced = savings_ledger._price_event(old_event)
    assert priced is not None
    assert priced[0] == pytest.approx(0.03)
    assert priced[1] == pytest.approx(0.03)
    # A new free-override event adds $0; the old $0.03 stands.
    assert savings_ledger.record_savings_event(
        tokens_before=110_000,
        tokens_after=100_000,
        model="zz-private-model-3825",
        source="proxy",
        saved_compression=0,
        saved_tool_schema=10_000,
        uncached_input_tokens=100_000,
        provider="openai",
        selected_pricing=(0.0, 0.0),
        pricing_override=True,
        path=str(path),
    )
    report = savings_ledger.aggregate_savings(str(path))
    assert report.lifetime["cost_effective_usd"] == pytest.approx(0.03)
    assert report.lifetime["cost_usd"] == pytest.approx(0.03)
    # And a writer that supplies no selection (the MCP path) still
    # writes no selection fields.
    assert savings_ledger.record_savings_event(
        tokens_before=2_000,
        tokens_after=1_000,
        model="unknown",
        source="mcp",
        path=str(path),
    )
    assert "sel" not in _read_ledger_events(path)[-1]


# --- Finding 5: one generic fallback selection across both modes ---------


def test_generic_fallback_selection_is_one_pair(catalog):
    from headroom.proxy import cost as cost_module
    from headroom.proxy.savings_tracker import GENERIC_FALLBACK_PRICING_PER_1M

    assert GENERIC_FALLBACK_PRICING_PER_1M == (3.0, 10.0)
    assert cost_module._UNKNOWN_MODEL_DEFAULT_PRICING_PER_1M == GENERIC_FALLBACK_PRICING_PER_1M


def test_no_resolver_spend_derives_the_generic_fallback(catalog):
    input_usd, read_usd, output_usd = _selected_spend_usd(
        "gemini-unlisted-3825",
        input_tokens=1_000,
        uncached_input_tokens=1_000,
        output_tokens=1_000,
        provider="gemini",
    )
    assert input_usd == pytest.approx(0.003)
    assert read_usd == pytest.approx(0.0)
    assert output_usd == pytest.approx(0.010)


def test_no_resolver_provider_matches_the_ledger_without_a_cost_tracker(catalog, tmp_path):
    from headroom.proxy.budget_basis_policy import PRICE_BASIS_ESTIMATED

    tracker = CostTracker()
    booked = tracker.record_tokens(
        "gemini-unlisted-3825",
        tokens_saved=0,
        tokens_sent=1_000,
        uncached_tokens=1_000,
        output_tokens=1_000,
        provider="gemini",
    )
    assert booked[0] == pytest.approx(0.003)
    assert booked[2] == pytest.approx(0.010)
    # The ledger stamps the generic fallback as the guess it is.
    assert tracker._costs[-1].price_basis == PRICE_BASIS_ESTIMATED

    with_booked = SavingsTracker(path=str(tmp_path / "with.json"), stateless=True)
    with_booked.record_request(
        model="gemini-unlisted-3825",
        input_tokens=1_000,
        tokens_saved=0,
        uncached_input_tokens=1_000,
        output_tokens=1_000,
        provider="gemini",
        selected_input_cost_usd=booked[0],
        selected_cache_read_cost_usd=booked[1],
        selected_output_cost_usd=booked[2],
    )
    without = SavingsTracker(path=str(tmp_path / "without.json"), stateless=True)
    without.record_request(
        model="gemini-unlisted-3825",
        input_tokens=1_000,
        tokens_saved=0,
        uncached_input_tokens=1_000,
        output_tokens=1_000,
        provider="gemini",
    )
    for savings in (with_booked, without):
        lifetime = savings._state["lifetime"]
        assert lifetime["total_input_cost_usd"] == pytest.approx(0.003)
        assert lifetime["total_output_cost_usd"] == pytest.approx(0.010)
        (bucket,) = savings._build_rollup(savings._state["history"], "day")
        assert bucket["total_output_cost_usd_delta"] == pytest.approx(0.010)


def test_no_resolver_cache_reads_match_the_ledger(catalog):
    tracker = CostTracker()
    booked = tracker.record_tokens(
        "gemini-unlisted-3825",
        tokens_saved=0,
        tokens_sent=100_000,
        cache_read_tokens=100_000,
        provider="gemini",
    )
    input_usd, read_usd, _ = _selected_spend_usd(
        "gemini-unlisted-3825",
        input_tokens=100_000,
        cache_read_tokens=100_000,
        provider="gemini",
    )
    # Reads at the generic selection's 50% convention in both modes.
    assert booked[0] == pytest.approx(0.15)
    assert input_usd == pytest.approx(booked[0])
    assert read_usd == pytest.approx(booked[1])


def test_no_resolver_output_savings_use_the_generic_output_rate(catalog):
    priced = estimate_request_savings_usd(
        "gemini-unlisted-3825",
        output_tokens_saved=1_000,
        uncached_input_tokens=1_000,
        provider="gemini",
    )
    # Shaped-away tokens at the generic selection's $10/M output rate,
    # the rate completion spend books beside them -- not $15/M.
    assert priced["output_shaping"] == pytest.approx(0.010)


def test_catalog_model_without_a_selection_keeps_the_estimator(catalog, tmp_path):
    derived = _selected_spend_usd(
        "gpt-4o",
        input_tokens=1_000,
        uncached_input_tokens=1_000,
        output_tokens=1_000,
    )
    assert derived == (None, None, None)
    savings = SavingsTracker(path=str(tmp_path / "savings.json"), stateless=True)
    savings.record_request(
        model="gpt-4o",
        input_tokens=1_000,
        tokens_saved=0,
        uncached_input_tokens=1_000,
        output_tokens=1_000,
    )
    lifetime = savings._state["lifetime"]
    assert lifetime["total_input_cost_usd"] == pytest.approx(0.0025)
    assert lifetime["total_output_cost_usd"] == pytest.approx(0.010)


def test_free_catalog_model_without_a_selection_books_zero(catalog, tmp_path, monkeypatch):
    import litellm

    monkeypatch.setitem(
        litellm.model_cost,
        "free-cat-3825",
        {
            "litellm_provider": "openai",
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
        },
    )
    resolve_rates.cache_clear()
    savings = SavingsTracker(path=str(tmp_path / "savings.json"), stateless=True)
    savings.record_request(
        model="free-cat-3825",
        input_tokens=1_000,
        tokens_saved=0,
        uncached_input_tokens=1_000,
        output_tokens=1_000,
    )
    lifetime = savings._state["lifetime"]
    # A catalog row priced $0 is a price, not a missing price: the
    # generic fallback must not invent charges for it.
    assert lifetime["total_input_cost_usd"] == pytest.approx(0.0)
    assert lifetime["total_output_cost_usd"] == pytest.approx(0.0)


# --- Finding 6: a zero-price selection is still a selection -------------


def _mixed_model_tracker(free_first: bool) -> CostTracker:
    tracker = CostTracker()
    free = {
        "tokens_saved": 0,
        "tokens_sent": 100_000,
        "cache_read_tokens": 100_000,
        "pricing": (0.0, 0.0),
        "pricing_override": True,
    }
    paid = {
        "tokens_saved": 0,
        "tokens_sent": 1_000,
        "uncached_tokens": 1_000,
        "pricing": (100.0, 200.0),
        "pricing_override": True,
    }
    order = [("gpt-5", free), ("gpt-4o", paid)]
    if not free_first:
        order.reverse()
    for model, kwargs in order:
        tracker.record_tokens(model, **kwargs)
    return tracker


def _openai_cache_metrics() -> PrometheusMetrics:
    metrics = PrometheusMetrics()
    metrics.cache_by_provider["openai"] = {
        "requests": 2,
        "hit_requests": 1,
        "cache_read_tokens": 100_000,
        "cache_write_tokens": 0,
        "cache_write_5m_tokens": 0,
        "cache_write_1h_tokens": 0,
        "cache_write_5m_requests": 0,
        "cache_write_1h_requests": 0,
        "uncached_input_tokens": 1_000,
        "bust_count": 0,
        "bust_write_tokens": 0,
    }
    return metrics


@pytest.mark.parametrize("free_first", [True, False])
def test_prefix_cache_stats_preserve_a_zero_price_selection(catalog, free_first):
    from headroom.proxy.cost import build_prefix_cache_stats

    tracker = _mixed_model_tracker(free_first)
    # Spend beside the savings: only the 1,000 paid tokens bill.
    assert tracker.stats()["total_input_cost_usd"] == pytest.approx(0.10)

    stats = build_prefix_cache_stats(_openai_cache_metrics(), tracker)
    provider = stats["by_provider"]["openai"]

    # The highest-volume model (gpt-5) is configured free, so its
    # 100,000 cache reads saved exactly $0 -- not $5 at gpt-4o's
    # $100/M rate, in either insertion order.
    assert provider["savings_usd"] == pytest.approx(0.0)
    assert provider["net_savings_usd"] == pytest.approx(0.0)
    assert provider["cache_pricing_source"] == "provider_resolved"
    assert stats["totals"]["savings_usd"] == pytest.approx(0.0)


def test_prefix_cache_stats_preserve_a_free_catalog_model(catalog, monkeypatch):
    """A catalog row priced $0 is a selection too, not a missing price."""
    import litellm

    from headroom.proxy.cost import build_prefix_cache_stats

    monkeypatch.setitem(
        litellm.model_cost,
        "gpt-5",
        {
            "litellm_provider": "openai",
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
        },
    )
    resolve_rates.cache_clear()
    tracker = CostTracker()
    tracker.record_tokens(
        "gpt-5",
        tokens_saved=0,
        tokens_sent=100_000,
        cache_read_tokens=100_000,
    )
    tracker.record_tokens(
        "gpt-4o",
        tokens_saved=0,
        tokens_sent=1_000,
        uncached_tokens=1_000,
    )

    stats = build_prefix_cache_stats(_openai_cache_metrics(), tracker)
    provider = stats["by_provider"]["openai"]

    # Pre-fix the $0 catalog row read as unpriced, the free model was
    # skipped, and its reads priced at gpt-4o's $2.50/M.
    assert provider["savings_usd"] == pytest.approx(0.0)
    assert stats["totals"]["savings_usd"] == pytest.approx(0.0)
