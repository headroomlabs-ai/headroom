"""A client-supplied ``model`` string must not grow per-model state without bound."""

from __future__ import annotations

import json

from headroom.proxy.cost import CostTracker
from headroom.proxy.persistent_metrics import (
    MAX_LABEL_LENGTH,
    MAX_TRACKED_MODELS,
)
from headroom.proxy.savings_tracker import SavingsTracker

_NAMES = MAX_TRACKED_MODELS + 50


def test_cost_tracker_per_model_maps_are_bounded():
    tracker = CostTracker()
    for i in range(_NAMES):
        tracker.record_tokens(f"m-{i}-" + "x" * 2000, tokens_saved=1, tokens_sent=10)

    assert len(tracker._requests_by_model) == MAX_TRACKED_MODELS + 1
    assert len(tracker._tokens_sent_by_model) == MAX_TRACKED_MODELS + 1
    assert tracker._requests_by_model["other"] == _NAMES - MAX_TRACKED_MODELS
    assert all(len(k) <= MAX_LABEL_LENGTH for k in tracker._requests_by_model)
    # Totals stay exact: over-cap requests are bucketed, not dropped.
    assert sum(tracker._tokens_sent_by_model.values()) == 10 * _NAMES


def test_estimated_basis_warning_set_is_bounded():
    import headroom.proxy.cost as cost_mod

    cost_mod._warned_estimated_basis_models.clear()
    tracker = CostTracker()
    for i in range(_NAMES):
        tracker.record_tokens(f"w-{i}", tokens_saved=0, tokens_sent=10)
    assert len(cost_mod._warned_estimated_basis_models) <= MAX_TRACKED_MODELS + 1
    cost_mod._warned_estimated_basis_models.clear()


def test_savings_tracker_by_model_is_bounded_and_persisted_small(tmp_path):
    path = tmp_path / "proxy_savings.json"
    tracker = SavingsTracker(path=str(path), save_flush_every=1)
    for i in range(_NAMES):
        tracker.record_request(model=f"s-{i}-" + "y" * 2000, input_tokens=100, tokens_saved=10)

    by_model = json.loads(path.read_text(encoding="utf-8"))["by_model"]
    assert len(by_model) == MAX_TRACKED_MODELS + 1
    assert all(len(k) <= MAX_LABEL_LENGTH for k in by_model)
    assert by_model["other"]["requests"] == _NAMES - MAX_TRACKED_MODELS
    assert sum(e["tokens_saved"] for e in by_model.values()) == 10 * _NAMES


def test_overflowing_passthrough_names_stay_out_of_processed_totals():
    tracker = CostTracker()
    for i in range(MAX_TRACKED_MODELS):
        tracker.record_tokens(f"passthrough:batch:m{i}", tokens_saved=1, tokens_sent=1)
    tracker.record_tokens("passthrough:batch:next", tokens_saved=10, tokens_sent=90)

    stats = tracker.stats()
    assert stats["total_tokens_saved"] == 0
    assert stats["total_input_tokens"] == 0
    assert "other" not in tracker._requests_by_model
    assert tracker._requests_by_model["passthrough:other"] == 1


def test_estimated_basis_warning_set_is_capped_across_resets():
    import headroom.proxy.cost as cost_mod

    cost_mod._warned_estimated_basis_models.clear()
    tracker = CostTracker()
    for i in range(3):
        for j in range(MAX_TRACKED_MODELS):
            tracker.record_tokens(f"r{i}-{j}", tokens_saved=0, tokens_sent=10)
        tracker.reset_runtime()
    assert len(cost_mod._warned_estimated_basis_models) <= MAX_TRACKED_MODELS
    cost_mod._warned_estimated_basis_models.clear()


def test_savings_history_checkpoints_clip_model_names(tmp_path):
    tracker = SavingsTracker(path=str(tmp_path / "proxy_savings.json"), save_flush_every=1)
    tracker.record_request(model="h-" + "z" * 2000, input_tokens=100, tokens_saved=10)

    history = json.loads((tmp_path / "proxy_savings.json").read_text(encoding="utf-8"))["history"]
    assert history
    assert all(len(point["model"]) <= MAX_LABEL_LENGTH for point in history)


def _saturate_with_unpriced_names(tracker: CostTracker) -> None:
    for i in range(MAX_TRACKED_MODELS):
        tracker.record_tokens(f"unpriced-{i}", tokens_saved=0, tokens_sent=0)


def test_priced_request_after_saturation_keeps_aggregate_dollars():
    control = CostTracker()
    control.record_tokens("gpt-4o", tokens_saved=0, tokens_sent=100_000, uncached_tokens=100_000)
    assert control.totals() == (100_000, 0.25)

    tracker = CostTracker()
    _saturate_with_unpriced_names(tracker)
    tracker.record_tokens("gpt-4o", tokens_saved=0, tokens_sent=100_000, uncached_tokens=100_000)

    assert tracker._requests_by_model["other"] == 1
    assert tracker.totals() == (100_000, 0.25)
    assert tracker.totals()[1] == tracker.period_cost_breakdown()["total_usd"]
    assert tracker.stats()["total_input_cost_usd"] == 0.25


def test_overflow_conserves_every_priced_stats_dollar_figure():
    kwargs = {
        "tokens_saved": 40_000,
        "tokens_sent": 60_000,
        "cache_read_tokens": 20_000,
        "cache_write_tokens": 10_000,
        "uncached_tokens": 30_000,
        "output_tokens": 5_000,
        "tool_schema_saved": 8_000,
    }
    control = CostTracker()
    control.record_tokens("gpt-4o", **kwargs)
    tracker = CostTracker()
    _saturate_with_unpriced_names(tracker)
    tracker.record_tokens("gpt-4o", **kwargs)

    want, got = control.stats(), tracker.stats()
    assert want["total_cost_usd"] > 0
    assert want["cache_aware_savings_usd"] > 0
    assert want["tool_savings_usd"] > 0
    for field in (
        "total_input_cost_usd",
        "output_cost_usd",
        "total_cost_usd",
        "savings_usd",
        "cache_aware_savings_usd",
        "tool_savings_usd",
    ):
        assert got[field] == want[field], field
    assert tracker.totals() == control.totals()


def test_overflow_keeps_cache_aware_savings_for_reviewer_probe():
    kwargs = {
        "tokens_saved": 40_000,
        "tokens_sent": 60_000,
        "cache_read_tokens": 20_000,
        "cache_write_tokens": 10_000,
        "uncached_tokens": 30_000,
        "output_tokens": 5_000,
    }
    control = CostTracker()
    control.record_tokens("gpt-4o", **kwargs)
    tracker = CostTracker()
    _saturate_with_unpriced_names(tracker)
    tracker.record_tokens("gpt-4o", **kwargs)
    assert control.stats()["cache_aware_savings_usd"] > 0
    assert tracker.stats()["cache_aware_savings_usd"] == control.stats()["cache_aware_savings_usd"]
    tracker.reset_runtime()
    assert tracker.stats()["cache_aware_savings_usd"] == 0.0
    assert tracker.stats()["tool_savings_usd"] == 0.0


def test_overflow_override_pricing_keeps_selected_dollars():
    """A folded override-priced request books the selected price, not the catalog.

    JerrettDavis review 2026-11-19 (#3825): with the model map saturated,
    gpt-4o at $100/$200 per 1M booked $20.20 in the ledger but stats()
    showed $0.51 -- the folded path re-resolved the catalog instead of
    using the selected override price. Fails before the fix (stats $0.51,
    totals $0.50).
    """
    kwargs = {
        "tokens_saved": 0,
        "tokens_sent": 200_000,
        "uncached_tokens": 200_000,
        "output_tokens": 1_000,
        "pricing": (100.0, 200.0),
        "pricing_override": True,
    }
    control = CostTracker()
    control.record_tokens("gpt-4o", **kwargs)
    tracker = CostTracker()
    _saturate_with_unpriced_names(tracker)
    tracker.record_tokens("gpt-4o", **kwargs)

    assert tracker.period_cost_breakdown()["total_usd"] == 20.20
    assert tracker.stats()["total_cost_usd"] == 20.20
    assert tracker.stats()["total_input_cost_usd"] == 20.0
    assert tracker.stats()["output_cost_usd"] == 0.2
    assert tracker.totals() == (200_000, 20.0)
    want, got = control.stats(), tracker.stats()
    for field in (
        "total_input_cost_usd",
        "output_cost_usd",
        "total_cost_usd",
    ):
        assert got[field] == want[field], field
    assert tracker.totals() == control.totals()


def test_overflow_unknown_cache_reads_keep_fallback_dollars():
    """A folded unknown model's cache reads book the shared fallback.

    JerrettDavis review 2026-11-19 (#3825): with the model map saturated,
    one million unknown-model cache reads booked $1.50 in the ledger while
    totals() showed $0.00 -- the folded path found no catalog price and
    booked nothing. Fails before the fix (totals $0.00).
    """
    kwargs = {
        "tokens_saved": 0,
        "tokens_sent": 1_000_000,
        "cache_read_tokens": 1_000_000,
        "uncached_tokens": 0,
        "output_tokens": 0,
    }
    control = CostTracker()
    control.record_tokens("made-up-model-zzz", **kwargs)
    tracker = CostTracker()
    _saturate_with_unpriced_names(tracker)
    tracker.record_tokens("made-up-model-zzz", **kwargs)

    assert tracker.period_cost_breakdown()["total_usd"] == 1.50
    assert tracker.totals() == (1_000_000, 1.5)
    assert tracker.stats()["total_input_cost_usd"] == 1.5
    assert tracker.totals() == control.totals()
    assert tracker.stats()["total_cost_usd"] == control.stats()["total_cost_usd"]


def test_overflowing_passthrough_names_add_no_dollars():
    tracker = CostTracker()
    for i in range(MAX_TRACKED_MODELS):
        tracker.record_tokens(f"passthrough:batch:m{i}", tokens_saved=0, tokens_sent=1)
    tracker.record_tokens(
        "passthrough:gpt-4o", tokens_saved=0, tokens_sent=100_000, uncached_tokens=100_000
    )
    assert tracker.stats()["total_input_cost_usd"] == 0.0


def test_overflow_override_pricing_keeps_replayed_savings():
    """A folded override-priced request keeps the fresh/replayed split.

    JerrettDavis review 2026-12-01 (#3825): merging main's replayed/fresh
    savings distinction with the branch's selected-price resolution must
    carry fresh_saved, replayed_saved, savings_long_context and
    selected_pricing through the combined folded path. Fails before the
    fix if the folded path re-resolves the catalog (stats $0.51-style) or
    prices the replayed share at catalog rates instead of the selected
    override (cache-aware savings disagree with the tracked control).
    """
    kwargs = {
        "tokens_saved": 5_000,
        "replayed_saved": 2_000,
        "tokens_sent": 200_000,
        "cache_read_tokens": 120_000,
        "cache_write_tokens": 10_000,
        "uncached_tokens": 70_000,
        "output_tokens": 1_000,
        "pricing": (100.0, 200.0),
        "pricing_override": True,
    }
    control = CostTracker()
    control.record_tokens("gpt-4o", **kwargs)
    tracker = CostTracker()
    _saturate_with_unpriced_names(tracker)
    tracker.record_tokens("gpt-4o", **kwargs)

    assert tracker.period_cost_breakdown()["total_usd"] == 14.20
    assert tracker.totals() == (200_000, 14.0)
    want, got = control.stats(), tracker.stats()
    for field in (
        "total_input_cost_usd",
        "output_cost_usd",
        "total_cost_usd",
        "savings_usd",
        "cache_aware_savings_usd",
    ):
        assert got[field] == want[field], field
    assert tracker.totals() == control.totals()
    # The replayed share prices as cached-prefix content, not live zone:
    # the same request with no replayed share saves more.
    fresh_only = CostTracker()
    _saturate_with_unpriced_names(fresh_only)
    fresh_only.record_tokens("gpt-4o", **{**kwargs, "replayed_saved": 0})
    assert got["cache_aware_savings_usd"] < fresh_only.stats()["cache_aware_savings_usd"]


def test_overflow_fallback_pricing_keeps_replayed_savings():
    """A folded unknown-model request keeps the fresh/replayed split.

    JerrettDavis review 2026-12-01 (#3825): same combined folded path as
    the override case, for the unknown-model fallback price ($3.00/$10 per
    1M). Fails before the fix if the folded replayed share is valued at
    catalog rates (none exist for an unknown model, so it would book $0)
    instead of the selected fallback.
    """
    kwargs = {
        "tokens_saved": 5_000,
        "replayed_saved": 2_000,
        "tokens_sent": 1_000_000,
        "cache_read_tokens": 800_000,
        "cache_write_tokens": 0,
        "uncached_tokens": 200_000,
        "output_tokens": 1_000,
    }
    control = CostTracker()
    control.record_tokens("made-up-model-zzz", **kwargs)
    tracker = CostTracker()
    _saturate_with_unpriced_names(tracker)
    tracker.record_tokens("made-up-model-zzz", **kwargs)

    assert tracker.period_cost_breakdown()["total_usd"] == 1.81
    assert tracker.totals() == (1_000_000, 1.8)
    assert tracker.stats()["total_input_cost_usd"] == 1.8
    want, got = control.stats(), tracker.stats()
    for field in (
        "total_input_cost_usd",
        "output_cost_usd",
        "total_cost_usd",
        "savings_usd",
        "cache_aware_savings_usd",
    ):
        assert got[field] == want[field], field
    assert tracker.totals() == control.totals()
    assert got["cache_aware_savings_usd"] > 0
    fresh_only = CostTracker()
    _saturate_with_unpriced_names(fresh_only)
    fresh_only.record_tokens("made-up-model-zzz", **{**kwargs, "replayed_saved": 0})
    assert got["cache_aware_savings_usd"] < fresh_only.stats()["cache_aware_savings_usd"]
