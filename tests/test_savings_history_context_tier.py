"""A late-repriced premium must land on the request that earned it.

``SavingsTracker.record_request`` is fed the cost tracker's cumulative total
*before* the current request is recorded (the metrics path runs first), so it
resolves the difference with ``max(previous + delta, passed_cumulative)``. When
the per-request delta is priced at base rates and the cumulative is tier-aware,
the cumulative wins on a long-context turn and the whole premium is booked
against the NEXT request's model and timestamp in the history.

These pin the two halves of the fix: the per-request input estimate prices the
model's long-context tier, and a two-request history attributes each step to its
own request.
"""

from __future__ import annotations

import tempfile
import types
from pathlib import Path

import pytest

from headroom.pricing.counterfactual import resolve_rates
from headroom.proxy import savings_tracker as st
from headroom.proxy.cost import CostTracker
from headroom.proxy.savings_tracker import SavingsTracker, _estimate_input_cost_usd

_CATALOG = {
    "long-model": {
        "input_cost_per_token": 1e-6,
        "input_cost_per_token_above_200k_tokens": 2e-6,
        # Publishes a write premium, so the resolver has a 5m/1h trade to derive:
        # 5m at the long tier is $2.50/M, and 1h derives to $4/M from that tier's
        # $2/M input. A row with no write fields bills writes at the input rate,
        # which would hide the TTL bug this file pins.
        "cache_creation_input_token_cost": 1.25e-6,
        "cache_creation_input_token_cost_above_200k_tokens": 2.5e-6,
        "output_cost_per_token": 1e-5,
    },
    "cheap-model": {
        "input_cost_per_token": 1e-5,
        "output_cost_per_token": 1e-5,
    },
}


def _billing_calculator(catalog: dict):
    """Stand-in for LiteLLM's calculator: an unpriced slice bills at list input.

    ``_estimate_input_cost_usd`` prices SPEND, so a catalog row that publishes no
    cache-read rate resolves it the way ``CostTracker`` does — through the model's
    billing calculator. Returning a flat 0 here would have made cache reads free
    and hidden exactly the divergence these tests exist to catch.
    """

    def _price(*, model, prompt_tokens, completion_tokens=0, **_kw):
        rate = (catalog.get(model) or {}).get("input_cost_per_token", 0.0)
        return (float(prompt_tokens) * float(rate or 0.0), 0.0)

    return _price


@pytest.fixture
def tiered_pricing(monkeypatch: pytest.MonkeyPatch) -> dict:
    """The same catalog on the savings side and the cost-tracker side."""
    from types import SimpleNamespace

    fake = SimpleNamespace(model_cost=_CATALOG, cost_per_token=_billing_calculator(_CATALOG))
    monkeypatch.setattr(st, "_get_litellm_module", lambda: fake)
    monkeypatch.setattr(st, "_resolve_litellm_model", lambda model: model)
    resolve_rates.cache_clear()
    monkeypatch.setattr("headroom.pricing.counterfactual._litellm", lambda: fake)
    monkeypatch.setattr(
        "headroom.pricing.litellm_pricing.resolve_litellm_model", lambda model: model
    )
    yield _CATALOG
    resolve_rates.cache_clear()


@pytest.fixture
def catalog_pricing(monkeypatch: pytest.MonkeyPatch):
    """Point the shared rate resolver at a catalog for the rest of the test.

    ``_estimate_input_cost_usd`` now prices through
    :func:`headroom.pricing.counterfactual.resolve_rates` — the same resolver the
    cost tracker uses — so a test has to swap the catalog there, not on this
    module's own litellm handle.
    """

    def _apply(catalog: dict) -> dict:
        fake = types.SimpleNamespace(
            model_cost=catalog, cost_per_token=_billing_calculator(catalog)
        )
        resolve_rates.cache_clear()
        monkeypatch.setattr("headroom.pricing.counterfactual._litellm", lambda: fake)
        monkeypatch.setattr(
            "headroom.pricing.litellm_pricing.resolve_litellm_model", lambda model: model
        )
        return catalog

    yield _apply
    resolve_rates.cache_clear()


def test_per_request_estimate_prices_the_upper_tier(tiered_pricing: dict) -> None:
    """250k tokens above a 200k threshold bills at the long-context rate."""
    assert _estimate_input_cost_usd("long-model", 100_000) == pytest.approx(0.1)
    assert _estimate_input_cost_usd("long-model", 250_000) == pytest.approx(0.5)


def test_history_books_a_late_premium_on_the_request_that_earned_it(
    tiered_pricing: dict, tmp_path
) -> None:
    cost_tracker = CostTracker()
    tracker = SavingsTracker(path=tmp_path / "savings.json", save_flush_every=1)

    def record(model: str, uncached: int) -> None:
        # The metrics path hands over the cumulative BEFORE this request is
        # recorded; the tracker then records it. Same order as outcome.py.
        total_tokens, total_cost = cost_tracker.totals()
        tracker.record_request(
            model=model,
            input_tokens=uncached,
            tokens_saved=0,
            uncached_input_tokens=uncached,
            output_tokens=1_000,
            total_input_tokens=total_tokens,
            total_input_cost_usd=total_cost,
        )
        cost_tracker.record_tokens(
            model,
            tokens_saved=0,
            tokens_sent=uncached,
            uncached_tokens=uncached,
            output_tokens=1_000,
        )

    record("long-model", 250_000)  # $0.50, at the long-context rate
    record("cheap-model", 1_000)  # $0.01

    lifetime = tracker._state["lifetime"]
    assert lifetime["total_input_cost_usd"] == pytest.approx(cost_tracker.totals()[1])

    history = [entry for entry in tracker._state["history"] if entry["total_input_cost_usd"]]
    assert [entry["model"] for entry in history] == ["long-model", "cheap-model"]
    long_model_step, cheap_model_step = history

    # The long turn's own premium is in ITS checkpoint, not deferred into the
    # next one: the second step is the second request's $0.01, not $0.25.
    assert long_model_step["total_input_cost_usd"] == pytest.approx(0.5)
    assert (
        cheap_model_step["total_input_cost_usd"] - long_model_step["total_input_cost_usd"]
    ) == pytest.approx(0.01)


def test_row_that_advertises_a_tier_without_a_tier_price_keeps_the_base_rate(
    catalog_pricing,
) -> None:
    """A ``None`` tier rate is an unpublished price, not a free one.

    The tier suffix is discovered from the row's own
    ``input_cost_per_token_above_<N>k_tokens`` field, but catalogs do publish
    rows that carry the field with a ``None`` value. Taking that at face value
    would price the request at $0 instead of the base rate it demonstrably
    bills at.
    """
    catalog_pricing(
        {
            "half-priced-model": {
                "input_cost_per_token": 1e-6,
                "input_cost_per_token_above_200k_tokens": None,
            }
        }
    )

    assert _estimate_input_cost_usd("half-priced-model", 250_000) == pytest.approx(0.25)


def test_tier_lookup_failure_does_not_break_request_recording(
    monkeypatch: pytest.MonkeyPatch, catalog_pricing
) -> None:
    """A tier helper that raises must degrade to base rates, not drop the request.

    ``record_request`` runs on the response path for every request; a catalog
    shape this code does not expect can cost accuracy, never bookkeeping.
    """
    import headroom.pricing.counterfactual as counterfactual

    def _boom(_info):
        raise RuntimeError("unexpected catalog shape")

    monkeypatch.setattr(counterfactual, "long_context_tier", _boom)
    catalog_pricing(
        {
            "long-model": {
                "input_cost_per_token": 1e-6,
                "input_cost_per_token_above_200k_tokens": 2e-6,
            }
        }
    )

    # Unpriceable once the resolver raises, so the blended fallback ($3/M):
    # accuracy is what an unexpected row shape can cost, never bookkeeping.
    assert _estimate_input_cost_usd("long-model", 250_000) == pytest.approx(0.75)


def test_rollup_read_cost_probe_stays_on_the_base_tier(tiered_pricing: dict, tmp_path) -> None:
    """The rollup's per-token read rate must be the BASE tier's.

    The rate is probed by pricing a cache read, and the token count IS the tier
    selector, so a 1M-token probe priced the upper tier for every model with a
    long-context row and reported it for buckets that never crossed the
    threshold. A 1-token probe cannot cross any model's threshold.
    """
    tracker = SavingsTracker(path=tmp_path / "savings.json", save_flush_every=1)
    history = [
        {
            "timestamp": "2026-03-27T09:00:00Z",
            "provider": "anthropic",
            "model": "long-model",
            "total_tokens_saved": 0,
            "cache_read_tokens": 0,
        },
        {
            "timestamp": "2026-03-27T09:30:00Z",
            "provider": "anthropic",
            "model": "long-model",
            "total_tokens_saved": 0,
            "cache_read_tokens": 1_000,
            "cache_savings_usd": 0.9,
        },
    ]

    bucket = tracker._build_rollup(history, "hour")[0]

    # long-model publishes no cache-read rate, so reads bill at the base input
    # rate — $1/M — not the long-context $2/M the 1M probe used to return.
    assert bucket["cache_read_cost_usd_delta"] == pytest.approx(0.001)


def test_unpublished_cache_rates_fall_back_to_the_base_rate(catalog_pricing) -> None:
    """A `None` cache rate must not throw the request onto the blended fallback.

    ``dict.get(key, fallback)`` returns a published ``None`` rather than the
    fallback, so multiplying it raised inside the try block and the whole
    request — input tokens included — was priced at $3/M.
    """
    catalog_pricing(
        {
            "half-priced-model": {
                "input_cost_per_token": 1e-5,
                "cache_read_input_token_cost": None,
                "cache_creation_input_token_cost": None,
            }
        }
    )

    assert _estimate_input_cost_usd("half-priced-model", 0, cache_read_tokens=1_000) == (
        pytest.approx(0.01)
    )
    assert _estimate_input_cost_usd("half-priced-model", 0, cache_write_tokens=1_000) == (
        pytest.approx(0.01)
    )


def test_one_hour_cache_writes_are_priced_at_their_own_ttl(tiered_pricing: dict, tmp_path) -> None:
    """A 1h write bills 2x base; the savings history has to carry that TTL.

    Long-context 5m writes are $2.50/M here and 1h writes $4/M, so a 250k 1h turn
    costs $1.00. Pricing it at the 5m rate reported $0.625, and because
    ``record_request`` reconciles the estimate against ``CostTracker.totals()``
    with ``max()``, the missing $0.375 landed on the next request's model and
    timestamp instead — which is what this pins.
    """
    cost_tracker = CostTracker()
    tracker = SavingsTracker(path=tmp_path / "savings.json", save_flush_every=1)

    def record(model: str, *, uncached: int = 0, write: int = 0, write_1h: int = 0) -> None:
        # Metrics first, cost second: the order outcome.py records in.
        total_tokens, total_cost = cost_tracker.totals()
        tracker.record_request(
            model=model,
            input_tokens=uncached + write,
            tokens_saved=0,
            cache_write_tokens=write,
            cache_write_1h_tokens=write_1h,
            uncached_input_tokens=uncached,
            output_tokens=1_000,
            total_input_tokens=total_tokens,
            total_input_cost_usd=total_cost,
        )
        cost_tracker.record_tokens(
            model,
            tokens_saved=0,
            tokens_sent=uncached + write,
            cache_write_tokens=write,
            cache_write_1h_tokens=write_1h,
            uncached_tokens=uncached,
            output_tokens=1_000,
        )

    record("long-model", write=250_000, write_1h=250_000)  # $1.00 at the 1h rate
    record("cheap-model", uncached=1_000)  # $0.01

    history = [entry for entry in tracker._state["history"] if entry["total_input_cost_usd"]]
    assert [entry["model"] for entry in history] == ["long-model", "cheap-model"]
    assert [entry["total_input_cost_usd"] for entry in history] == [
        pytest.approx(1.00),
        pytest.approx(1.01),
    ]


def test_savings_history_spend_matches_the_tracker_when_cache_reads_are_unpriced(
    catalog_pricing, tmp_path
) -> None:
    """Reported spend must use the BILLED cache-rate fallback, like the tracker.

    $1/M input, $2/M above 200k, no published cache-read price, and a calculator
    that bills reads at $1/M. Reading 250k tokens therefore costs $0.25, not the
    $0.50 the counterfactual fallback implied by pricing reads at the tier's
    input rate — and since ``record_request`` keeps the larger of its estimate
    and the tracker total, the excess $0.25 was booked against the next request
    and never released.
    """
    catalog = {
        "reader-model": {
            "input_cost_per_token": 1e-6,
            "input_cost_per_token_above_200k_tokens": 2e-6,
        },
        "expensive-model": {"input_cost_per_token": 1e-5},
    }
    catalog_pricing(catalog)

    cost_tracker = CostTracker()
    tracker = SavingsTracker(path=tmp_path / "savings.json", save_flush_every=1)

    def record(model: str, *, reads: int = 0, uncached: int = 0) -> None:
        total_tokens, total_cost = cost_tracker.totals()
        tracker.record_request(
            model=model,
            input_tokens=reads + uncached,
            tokens_saved=0,
            cache_read_tokens=reads,
            uncached_input_tokens=uncached,
            output_tokens=1_000,
            total_input_tokens=total_tokens,
            total_input_cost_usd=total_cost,
        )
        cost_tracker.record_tokens(
            model,
            tokens_saved=0,
            tokens_sent=reads + uncached,
            cache_read_tokens=reads,
            uncached_tokens=uncached,
            output_tokens=1_000,
        )

    record("reader-model", reads=250_000)  # $0.25 of reads at the billed rate
    record("expensive-model", uncached=1_000)  # $0.01

    history = [entry for entry in tracker._state["history"] if entry["total_input_cost_usd"]]
    assert [entry["total_input_cost_usd"] for entry in history] == [
        pytest.approx(0.25),
        pytest.approx(0.26),
    ]
    # Parity with the tracker, which is what the budget path reports.
    assert tracker._state["lifetime"]["total_input_cost_usd"] == pytest.approx(
        cost_tracker.totals()[1]
    )
    assert cost_tracker.totals()[1] == pytest.approx(0.26)


def test_rollup_prices_long_context_reads_at_the_checkpoint_tier(catalog_pricing, tmp_path) -> None:
    """The rollup's read cost must use the tier the checkpoint actually billed.

    $0.10/M base cache reads, $0.20/M above 200k. A checkpoint carrying 250,000
    cache reads billed $0.05; a fixed one-token probe reported the base rate and
    showed $0.025 — half of what the request cost, with no way to reconcile it
    against ``total_input_cost_usd``. The tier is read from the checkpoint's own
    ``request_input_tokens``: the ``total_input_tokens`` beside it is a lifetime
    counter, so deriving the tier from a delta prices a trimmed history wrong.
    """
    catalog_pricing(
        {
            "reader-model": {
                # The tier itself is declared by the input field; the read rate
                # carries its own above-threshold variant.
                "input_cost_per_token": 1e-6,
                "input_cost_per_token_above_200k_tokens": 2e-6,
                "cache_read_input_token_cost": 1e-7,
                "cache_read_input_token_cost_above_200k_tokens": 2e-7,
            }
        }
    )
    tracker = SavingsTracker(path=tmp_path / "savings.json", save_flush_every=1)
    history = [
        {
            "timestamp": "2026-03-27T09:00:00Z",
            "provider": "anthropic",
            "model": "reader-model",
            "total_tokens_saved": 0,
            "cache_read_tokens": 0,
            "total_input_tokens": 0,
        },
        {
            "timestamp": "2026-03-27T09:30:00Z",
            "provider": "anthropic",
            "model": "reader-model",
            "total_tokens_saved": 0,
            "cache_read_tokens": 250_000,
            "total_input_tokens": 250_000,
            "request_input_tokens": 250_000,
            "request_cache_read_tokens": 250_000,
        },
    ]

    bucket = tracker._build_rollup(history, "hour")[0]

    assert bucket["cache_read_cost_usd_delta"] == pytest.approx(0.05)


_READ_HISTORY_CATALOG = {
    "reader": {
        "input_cost_per_token": 1e-6,
        "cache_read_input_token_cost": 2e-7,
    }
}


def _record_reads(catalog_pricing, steps, *, keep_last: int | None = None):
    catalog_pricing(_READ_HISTORY_CATALOG)
    cost_tracker = CostTracker()
    tracker = SavingsTracker(path=Path(tempfile.mkdtemp()) / "savings.json", save_flush_every=1)
    for reads, uncached in steps:
        total_tokens, total_cost = cost_tracker.totals()
        tracker.record_request(
            model="reader",
            input_tokens=reads + uncached,
            tokens_saved=0,
            cache_read_tokens=reads,
            uncached_input_tokens=uncached,
            output_tokens=0,
            total_input_tokens=total_tokens,
            total_input_cost_usd=total_cost,
        )
        cost_tracker.record_tokens(
            "reader",
            tokens_saved=0,
            tokens_sent=reads + uncached,
            cache_read_tokens=reads,
            uncached_tokens=uncached,
            output_tokens=0,
        )
    history = tracker._state["history"]
    if keep_last is not None:
        history = history[-keep_last:]
    return tracker._build_rollup(history, "hour")


def test_replayed_reads_are_not_double_priced_after_history_retention(catalog_pricing) -> None:
    """Two 150k read requests: reads report the same dollars as the input spend.

    Whole history: $0.06 of reads against $0.06 of spend. Retained to the newest
    checkpoint alone, the bucket must still report $0.06 of reads: the
    checkpoint persists the LIFETIME billed read dollars, so the token counter
    (300k), read dollars ($0.06) and input spend ($0.06) all describe the same
    scope. Pricing only the retained request's own 150k reads reported $0.03,
    half the spend it sat beside.
    """
    whole = _record_reads(catalog_pricing, [(150_000, 0), (150_000, 0)])[0]
    assert whole["cache_read_tokens_delta"] == 300_000
    assert whole["cache_read_cost_usd_delta"] == pytest.approx(0.06)
    assert whole["total_input_cost_usd_delta"] == pytest.approx(0.06)

    retained = _record_reads(catalog_pricing, [(150_000, 0), (150_000, 0)], keep_last=1)[0]
    assert retained["cache_read_tokens_delta"] == 300_000
    assert retained["cache_read_cost_usd_delta"] == pytest.approx(0.06)
    assert retained["total_input_cost_usd_delta"] == pytest.approx(0.06)


def test_uncached_then_reads_prices_the_reads_at_the_read_rate(catalog_pricing) -> None:
    """150k uncached then 150k reads: $0.15 + $0.03, and reads report $0.03.

    The read slice is $0.03 at the published read rate. Reporting $0.015 would
    price it at the base input rate instead, half of what the request cost.
    """
    bucket = _record_reads(catalog_pricing, [(0, 150_000), (150_000, 0)])[0]

    assert bucket["cache_read_cost_usd_delta"] == pytest.approx(0.03)
    assert bucket["total_input_cost_usd_delta"] == pytest.approx(0.18)


def test_a_legacy_checkpoint_without_per_request_input_is_not_promoted_to_the_long_tier(
    catalog_pricing, tmp_path
) -> None:
    """No ``request_input_tokens`` means the tier is unknown, so price the base one.

    A row written before per-request counters existed only carries lifetime
    totals. Reading the tier off its delta promotes a 150k base-rate request to
    the long tier as soon as the lifetime crosses 200k — $0.03 of reads against
    $0.03 of spend, double what the reads cost. Unknown tier prices at the base
    rate those rows were billed: $0.015.
    """
    catalog_pricing(
        {
            "reader-model": {
                "input_cost_per_token": 1e-6,
                "input_cost_per_token_above_200k_tokens": 2e-6,
                "cache_read_input_token_cost": 1e-7,
                "cache_read_input_token_cost_above_200k_tokens": 2e-7,
            }
        }
    )
    tracker = SavingsTracker(path=tmp_path / "savings.json", save_flush_every=1)
    history = [
        {
            "timestamp": "2026-03-27T09:00:00Z",
            "provider": "anthropic",
            "model": "reader-model",
            "total_tokens_saved": 0,
            "cache_read_tokens": 0,
            "total_input_tokens": 150_000,
            "total_input_cost_usd": 0.15,
        },
        {
            "timestamp": "2026-03-27T10:30:00Z",
            "provider": "anthropic",
            "model": "reader-model",
            "total_tokens_saved": 0,
            "cache_read_tokens": 150_000,
            "total_input_tokens": 300_000,
            "total_input_cost_usd": 0.18,
        },
    ]

    bucket = tracker._build_rollup(history, "hour")[1]

    assert bucket["total_input_cost_usd_delta"] == pytest.approx(0.03)
    assert bucket["cache_read_cost_usd_delta"] == pytest.approx(0.015)


def test_per_request_counters_survive_a_restart(catalog_pricing, tmp_path) -> None:
    """A saved checkpoint keeps its own tier counters, so /stats-history agrees.

    ``_normalize_history_entry`` shapes every entry on load; dropping the
    per-request counters there made a restarted proxy price long-context reads
    at the base rate, contradicting what the request itself recorded.
    """
    catalog_pricing(
        {
            "reader-model": {
                "input_cost_per_token": 1e-6,
                "input_cost_per_token_above_200k_tokens": 2e-6,
                "cache_read_input_token_cost": 1e-7,
                "cache_read_input_token_cost_above_200k_tokens": 2e-7,
            }
        }
    )
    path = tmp_path / "savings.json"
    tracker = SavingsTracker(path=path, save_flush_every=1)
    tracker.record_request(
        model="reader-model",
        input_tokens=250_000,
        tokens_saved=0,
        cache_read_tokens=250_000,
        uncached_input_tokens=0,
        output_tokens=0,
    )
    tracker.flush()
    before = tracker._build_rollup(tracker._state["history"], "hour")[0]

    restarted = SavingsTracker(path=path, save_flush_every=1)
    after = restarted._build_rollup(restarted._state["history"], "hour")[0]

    assert before["cache_read_cost_usd_delta"] == pytest.approx(0.05)
    assert after["cache_read_cost_usd_delta"] == pytest.approx(0.05)
    # The cumulative billed read dollars survive the same normalization, so a
    # retained history still reports lifetime-consistent dollars after restart.
    retained = restarted._build_rollup(restarted._state["history"][-1:], "hour")[0]
    assert retained["cache_read_cost_usd_delta"] == pytest.approx(0.05)


def _legacy_state(tmp_path, *, model: str | None) -> Path:
    """A state file written before the cumulative read-dollar field existed.

    200,000 reads billed $0.04 at the fixed $0.20/M read rate. Neither the
    lifetime block nor the checkpoint carries ``cache_read_cost_usd``.
    """
    import json
    from datetime import datetime, timedelta, timezone

    checkpoint = {
        "timestamp": (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(),
        "provider": "anthropic",
        "total_tokens_saved": 0,
        "compression_savings_usd": 0.0,
        "cache_read_tokens": 200_000,
        "total_input_tokens": 200_000,
        "total_input_cost_usd": 0.04,
    }
    if model is not None:
        checkpoint["model"] = model
    path = tmp_path / "savings.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": st.SCHEMA_VERSION,
                "lifetime": {
                    "requests": 1,
                    "tokens_saved": 0,
                    "compression_savings_usd": 0.0,
                    "compression_savings_list_usd": 0.0,
                    "cache_read_tokens": 200_000,
                    "total_input_tokens": 200_000,
                    "total_input_cost_usd": 0.04,
                },
                "history": [checkpoint],
            }
        ),
        encoding="utf-8",
    )
    return path


def _upgrade_and_record(path: Path) -> SavingsTracker:
    """Load the legacy state, record one 50,000-read request, save and reload."""
    tracker = SavingsTracker(path=path, save_flush_every=1)
    tracker.record_request(
        model="reader",
        input_tokens=50_000,
        tokens_saved=0,
        cache_read_tokens=50_000,
        uncached_input_tokens=0,
        output_tokens=0,
        total_input_tokens=200_000,
        total_input_cost_usd=0.04,
    )
    tracker.flush()
    return SavingsTracker(path=path, save_flush_every=1)


def _read_spend(tracker: SavingsTracker, history: list) -> tuple[int, float, float | None]:
    buckets = tracker._build_rollup(history, "hour")
    costs = [b["cache_read_cost_usd_delta"] for b in buckets]
    return (
        sum(b["cache_read_tokens_delta"] for b in buckets),
        sum(b["total_input_cost_usd_delta"] for b in buckets),
        None if None in costs else sum(costs),
    )


def test_upgrade_seeds_cumulative_read_dollars_from_legacy_history(
    catalog_pricing, tmp_path
) -> None:
    """Pre-upgrade read dollars survive history retention after an upgrade.

    Starting the new cumulative field at zero made the first post-upgrade
    checkpoint carry only its own $0.01, so a history trimmed to it reported
    $0.01 of reads beside 250,000 lifetime reads and $0.05 of input spend.
    Seeding from the legacy history keeps every retention at $0.05.
    """
    catalog_pricing(_READ_HISTORY_CATALOG)
    restarted = _upgrade_and_record(_legacy_state(tmp_path, model="reader"))
    history = restarted._state["history"]

    assert restarted._state["lifetime"]["cache_read_cost_usd"] == pytest.approx(0.05)
    reads, spend, read_cost = _read_spend(restarted, history)
    assert (reads, spend, read_cost) == (250_000, pytest.approx(0.05), pytest.approx(0.05))
    reads, spend, read_cost = _read_spend(restarted, history[-1:])
    assert (reads, spend, read_cost) == (250_000, pytest.approx(0.05), pytest.approx(0.05))


@pytest.mark.parametrize("read_rate", [2e-7, 1e-6])
def test_upgrade_with_unpriceable_legacy_reads_keeps_read_dollars_unknown(
    catalog_pricing, tmp_path, read_rate: float
) -> None:
    """Legacy reads that cannot be priced leave the cumulative unknown, never zero.

    A checkpoint with no model cannot be priced, so there is no complete seed.
    The lifetime field stays ``None`` instead of restarting at $0, new
    checkpoints keep falling back to per-checkpoint pricing, and the rollup
    still reports the legacy bucket's read cost as unknown.

    The unknown must also survive retention and a restart. Reading an explicit
    ``null`` as a missing field re-seeded it from the retained checkpoint, which
    priced the 200,000 omitted legacy reads at the NEW model's rate: $0.05 at
    $0.20/M, $0.25 at $1/M, neither of which anything ever billed.
    """
    import json

    catalog = {
        "reader": {**_READ_HISTORY_CATALOG["reader"], "cache_read_input_token_cost": read_rate}
    }
    catalog_pricing(catalog)
    path = _legacy_state(tmp_path, model=None)
    restarted = _upgrade_and_record(path)
    history = restarted._state["history"]

    assert restarted._state["lifetime"]["cache_read_cost_usd"] is None
    assert history[-1]["cache_read_cost_usd"] is None
    assert _read_spend(restarted, history)[2] is None

    # Retain only the newest checkpoint, then restart.
    state = json.loads(path.read_text(encoding="utf-8"))
    state["history"] = state["history"][-1:]
    path.write_text(json.dumps(state), encoding="utf-8")
    trimmed = SavingsTracker(path=path, save_flush_every=1)
    trimmed.flush()
    reloaded = SavingsTracker(path=path, save_flush_every=1)

    for tracker in (trimmed, reloaded):
        assert tracker._state["lifetime"]["cache_read_cost_usd"] is None
        assert tracker._state["history"][-1]["cache_read_cost_usd"] is None
        reads, _spend, read_cost = _read_spend(tracker, tracker._state["history"])
        assert reads == 250_000
        assert read_cost is None


def test_mixed_legacy_hourly_series_prices_the_attributable_delta(
    catalog_pricing, tmp_path
) -> None:
    """A model-less legacy checkpoint blanks only its own bucket, not later ones.

    Two legacy checkpoints an hour apart, neither carrying per-request counters
    or cumulative read dollars: the first has 200,000 cumulative reads and no
    model, the second 250,000 cumulative reads and a known model priced at
    $0.20/M. The first bucket's reads are unpriceable (None), but the second
    bucket's 50,000-read delta has a retained predecessor, so it belongs to the
    known model and reports $0.01.
    """
    import json
    from datetime import datetime, timedelta, timezone

    catalog_pricing(_READ_HISTORY_CATALOG)
    hour = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    first_ts = (hour - timedelta(hours=2)).isoformat()
    second_ts = (hour - timedelta(hours=1)).isoformat()
    path = tmp_path / "savings.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": st.SCHEMA_VERSION,
                "lifetime": {
                    "requests": 2,
                    "tokens_saved": 0,
                    "compression_savings_usd": 0.0,
                    "compression_savings_list_usd": 0.0,
                    "cache_read_tokens": 250_000,
                    "total_input_tokens": 250_000,
                    "total_input_cost_usd": 0.05,
                },
                "history": [
                    {
                        "timestamp": first_ts,
                        "provider": "anthropic",
                        "total_tokens_saved": 0,
                        "compression_savings_usd": 0.0,
                        "cache_read_tokens": 200_000,
                        "total_input_tokens": 200_000,
                        "total_input_cost_usd": 0.04,
                    },
                    {
                        "timestamp": second_ts,
                        "provider": "anthropic",
                        "model": "reader",
                        "total_tokens_saved": 0,
                        "compression_savings_usd": 0.0,
                        "cache_read_tokens": 250_000,
                        "total_input_tokens": 250_000,
                        "total_input_cost_usd": 0.05,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    tracker = SavingsTracker(path=path, save_flush_every=1)
    hourly = tracker.history_response()["series"]["hourly"]

    assert [b["cache_read_tokens_delta"] for b in hourly] == [200_000, 50_000]
    assert hourly[0]["cache_read_cost_usd_delta"] is None
    assert hourly[1]["cache_read_cost_usd_delta"] == pytest.approx(0.01)


def test_sub_microdollar_read_charges_survive_retention_and_reload(
    catalog_pricing, tmp_path
) -> None:
    """Ten one-token reads at $0.20/M report $0.000002 after retention and reload.

    Each request bills $0.0000002, below 6-decimal cumulative rounding: every
    request rounded the running total back to 0, and a history trimmed to the
    newest checkpoint then reported $0 of reads instead of $0.000002.
    """
    catalog_pricing(_READ_HISTORY_CATALOG)
    path = tmp_path / "savings.json"
    tracker = SavingsTracker(path=path, max_history_points=1, save_flush_every=1)
    for _ in range(10):
        tracker.record_request(
            model="reader",
            input_tokens=1,
            tokens_saved=0,
            cache_read_tokens=1,
            uncached_input_tokens=0,
            output_tokens=0,
        )
    tracker.flush()

    reopened = SavingsTracker(path=path, max_history_points=1, save_flush_every=1)
    assert len(reopened._state["history"]) == 1
    assert reopened._state["lifetime"]["cache_read_cost_usd"] == pytest.approx(0.000002)
    hourly = reopened.history_response()["series"]["hourly"]
    assert sum(b["cache_read_tokens_delta"] for b in hourly) == 10
    assert sum(b["cache_read_cost_usd_delta"] for b in hourly) == pytest.approx(0.000002)


def test_migrated_seed_uses_unrounded_hourly_totals(catalog_pricing, tmp_path) -> None:
    """The upgrade seed must sum exact charges, not rounded hourly buckets.

    Two legacy hours on the same day each carry 9 reads at $0.0000256/read:
    $0.0002304 per hour, displayed as $0.000230 in the hourly series, while the
    daily bucket rounds the combined $0.0004608 to $0.000461. Seeding the
    lifetime counter from the rounded hourly buckets stored $0.000460, which
    future checkpoints then carried forward as a different lifetime total.
    """
    import json
    from datetime import datetime, timedelta, timezone

    catalog_pricing(
        {
            "reader": {
                "input_cost_per_token": 1e-6,
                "cache_read_input_token_cost": 2.56e-5,
            }
        }
    )
    day = (datetime.now(timezone.utc) - timedelta(days=1)).replace(
        hour=9, minute=0, second=0, microsecond=0
    )
    path = tmp_path / "savings.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": st.SCHEMA_VERSION,
                "lifetime": {
                    "requests": 2,
                    "tokens_saved": 0,
                    "compression_savings_usd": 0.0,
                    "compression_savings_list_usd": 0.0,
                    "cache_read_tokens": 18,
                    "total_input_tokens": 18,
                    "total_input_cost_usd": 0.0,
                },
                "history": [
                    {
                        "timestamp": day.isoformat(),
                        "provider": "anthropic",
                        "model": "reader",
                        "total_tokens_saved": 0,
                        "compression_savings_usd": 0.0,
                        "cache_read_tokens": 9,
                        "total_input_tokens": 9,
                        "total_input_cost_usd": 0.0,
                    },
                    {
                        "timestamp": (day + timedelta(hours=1, minutes=15)).isoformat(),
                        "provider": "anthropic",
                        "model": "reader",
                        "total_tokens_saved": 0,
                        "compression_savings_usd": 0.0,
                        "cache_read_tokens": 18,
                        "total_input_tokens": 18,
                        "total_input_cost_usd": 0.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    tracker = SavingsTracker(path=path, save_flush_every=1)
    series = tracker.history_response()["series"]

    assert tracker._state["lifetime"]["cache_read_cost_usd"] == pytest.approx(0.0004608)
    assert [b["cache_read_cost_usd_delta"] for b in series["hourly"]] == [
        pytest.approx(0.000230),
        pytest.approx(0.000230),
    ]
    assert series["daily"][0]["cache_read_cost_usd_delta"] == pytest.approx(0.000461)


def test_partial_breakdown_straddling_the_threshold_picks_one_tier(
    catalog_pricing, tmp_path
) -> None:
    """The reported total and a partial breakdown must select one tier.

    250,000 input tokens with only 100,000 of them reported as cache reads: the
    provider tiers the full forwarded prompt, so the reads bill at the long
    rate ($0.20/M → $0.02). Billing the reads off the breakdown sum alone put
    the estimate on the base rate ($0.01) while ``CostTracker`` charged $0.02,
    and the persisted read dollars followed the wrong rule too.
    """
    catalog_pricing(
        {
            "tiered-reads": {
                "input_cost_per_token": 1e-6,
                "input_cost_per_token_above_200k_tokens": 2e-6,
                "cache_read_input_token_cost": 1e-7,
                "cache_read_input_token_cost_above_200k_tokens": 2e-7,
            },
            "expensive-model": {"input_cost_per_token": 1e-5},
        }
    )

    cost_tracker = CostTracker()
    tracker = SavingsTracker(path=tmp_path / "savings.json", save_flush_every=1)

    def record(model: str, *, input_tokens: int, reads: int = 0, uncached: int = 0) -> None:
        # Metrics first: the history reconciles against the tracker total that
        # predates this request, as the proxy does.
        total_tokens, total_cost = cost_tracker.totals()
        tracker.record_request(
            model=model,
            input_tokens=input_tokens,
            tokens_saved=0,
            cache_read_tokens=reads,
            uncached_input_tokens=uncached,
            output_tokens=10,
            total_input_tokens=total_tokens,
            total_input_cost_usd=total_cost,
        )
        cost_tracker.record_tokens(
            model,
            tokens_saved=0,
            tokens_sent=input_tokens,
            cache_read_tokens=reads,
            uncached_tokens=uncached,
            output_tokens=10,
        )

    record("tiered-reads", input_tokens=250_000, reads=100_000)  # $0.02 at the long rate
    record("expensive-model", input_tokens=100, uncached=100)  # $0.001

    history = [entry["total_input_cost_usd"] for entry in tracker._state["history"]]
    assert history == [pytest.approx(0.02), pytest.approx(0.021)]
    assert cost_tracker.totals()[1] == pytest.approx(0.021)
    assert tracker._state["lifetime"]["total_input_cost_usd"] == pytest.approx(
        cost_tracker.totals()[1]
    )
    # The persisted read dollars use the same tier decision as the spend.
    assert tracker._state["lifetime"]["cache_read_cost_usd"] == pytest.approx(0.02)
