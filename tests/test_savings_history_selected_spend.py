"""Daily history must carry the dollars the ledger booked (#3825).

Re-review probe: without LiteLLM, with ``HEADROOM_MODEL_LIMITS`` pricing
``private-chat`` at [1, 2], one fully-cached OpenAI outcome (1M provider
input tokens, all cache reads, zero output) booked $0.50 in the cost
ledger and ``totals()`` -- but the daily history reported $1.50 for both
input and cache reads. Built-in ``gpt-4o-mini`` booked $0.075 against
the same $1.50 history; only the unconfigured unknown-model control
agreed ($1.50 both sides).

Root cause: the outcome funnel recorded metrics BEFORE the cost tracker,
and the savings tracker repriced the request through its own estimator,
which knows neither operator overrides nor the provider's built-in
table. The funnel now books the ledger first and carries its
selected-price dollars into history verbatim; under ``--no-cost`` the
history derives the same selection from the provider-resolved price.

These tests run the real ``emit_request_outcome`` funnel against real
``PrometheusMetrics``/``SavingsTracker``/``CostTracker`` instances and
assert fully-cached (and mixed-bucket) spend agrees across both
trackers, in the lifetime totals and in the daily rollup.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from headroom.proxy.outcome import RequestOutcome, emit_request_outcome

UNKNOWN_MODEL = "zz-made-up-model-3825"  # unknown to every price source


@pytest.fixture()
def no_litellm(monkeypatch):
    import headroom.pricing.counterfactual as counterfactual_mod
    import headroom.proxy.cost as cost_mod
    import headroom.proxy.savings_tracker as savings_mod

    monkeypatch.setattr(cost_mod, "_get_litellm_module", lambda: None)
    monkeypatch.setattr(savings_mod, "_get_litellm_module", lambda: None)
    monkeypatch.setattr(counterfactual_mod, "_litellm", lambda: None)
    counterfactual_mod.resolve_rates.cache_clear()
    yield
    counterfactual_mod.resolve_rates.cache_clear()


@pytest.fixture()
def model_limits(monkeypatch):
    monkeypatch.setenv(
        "HEADROOM_MODEL_LIMITS",
        json.dumps({"openai": {"pricing": {"private-chat": [1, 2]}}}),
    )


class _Handler:
    """Funnel stub with the real trackers and the real OpenAI provider."""

    def __init__(self, metrics, cost_tracker):
        from headroom.providers.openai import OpenAIProvider

        self.metrics = metrics
        self.cost_tracker = cost_tracker
        self.logger = None
        self.openai_provider = OpenAIProvider()


def _rig(tmp_path, *, with_cost_tracker=True):
    from headroom.proxy.cost import CostTracker
    from headroom.proxy.prometheus_metrics import PrometheusMetrics
    from headroom.proxy.savings_tracker import SavingsTracker

    savings = SavingsTracker(path=str(tmp_path / "savings.json"), stateless=True)
    cost = CostTracker() if with_cost_tracker else None
    metrics = PrometheusMetrics(savings_tracker=savings, cost_tracker=cost, stateless=True)
    return _Handler(metrics, cost), savings, cost


def _emit(handler, model, *, cache_read=1_000_000, uncached=0, output=0):
    total = cache_read + uncached
    asyncio.run(
        emit_request_outcome(
            handler,
            RequestOutcome(
                request_id=f"history-{model}",
                provider="openai",
                model=model,
                original_tokens=total,
                optimized_tokens=total,
                output_tokens=output,
                tokens_saved=0,
                attempted_input_tokens=total,
                provider_input_tokens=total,
                uncached_input_tokens=uncached,
                cache_read_tokens=cache_read,
                cache_write_tokens=0,
            ),
        )
    )


def _day_bucket(savings):
    (bucket,) = savings._build_rollup(savings._state["history"], "day")
    return bucket


@pytest.mark.parametrize(
    "model,expected_input_usd",
    [
        # Operator override [1, 2]: reads at the 50% convention.
        ("private-chat", 0.50),
        # Built-in table: $0.15/M input, reads at $0.075/M.
        ("gpt-4o-mini", 0.075),
        # Control: the shared unknown-model fallback, reads at $1.50/M.
        (UNKNOWN_MODEL, 1.50),
    ],
)
def test_fully_cached_spend_agrees_across_trackers(
    no_litellm, model_limits, tmp_path, model, expected_input_usd
):
    handler, savings, cost = _rig(tmp_path)
    _emit(handler, model)

    # Ledger side: totals() and the stats card.
    assert cost.totals()[1] == pytest.approx(expected_input_usd)
    assert cost.stats()["total_input_cost_usd"] == pytest.approx(expected_input_usd)

    # History side: lifetime totals and the daily rollup carry the same
    # selected dollars, for the input total and its cache-read component.
    lifetime = savings._state["lifetime"]
    assert lifetime["total_input_cost_usd"] == pytest.approx(expected_input_usd)
    assert lifetime["cache_read_cost_usd"] == pytest.approx(expected_input_usd)
    bucket = _day_bucket(savings)
    assert bucket["total_input_cost_usd_delta"] == pytest.approx(expected_input_usd)
    assert bucket["cache_read_cost_usd_delta"] == pytest.approx(expected_input_usd)
    assert bucket["cache_read_tokens_delta"] == 1_000_000


def test_mixed_buckets_and_output_carry_selected_dollars(no_litellm, model_limits, tmp_path):
    """Reads, uncached input, and output all book at the override rates."""
    handler, savings, cost = _rig(tmp_path)
    _emit(handler, "private-chat", cache_read=500_000, uncached=500_000, output=100_000)

    # Input: 500k reads x $0.50/M + 500k uncached x $1.00/M = $0.75.
    # Output: 100k x $2.00/M = $0.20.
    assert cost.totals()[1] == pytest.approx(0.75)
    assert cost.stats()["output_cost_usd"] == pytest.approx(0.20)

    lifetime = savings._state["lifetime"]
    assert lifetime["total_input_cost_usd"] == pytest.approx(0.75)
    assert lifetime["cache_read_cost_usd"] == pytest.approx(0.25)
    assert lifetime["total_output_cost_usd"] == pytest.approx(0.20)
    bucket = _day_bucket(savings)
    assert bucket["total_input_cost_usd_delta"] == pytest.approx(0.75)
    assert bucket["cache_read_cost_usd_delta"] == pytest.approx(0.25)
    assert bucket["total_output_cost_usd_delta"] == pytest.approx(0.20)


@pytest.mark.parametrize(
    "model,expected_input_usd",
    [("private-chat", 0.50), ("gpt-4o-mini", 0.075), (UNKNOWN_MODEL, 1.50)],
)
def test_no_cost_history_derives_the_selected_price(
    no_litellm, model_limits, tmp_path, model, expected_input_usd
):
    """``--no-cost``: no ledger to carry dollars from, so history derives
    the same selection from the provider-resolved price instead of
    falling back to the unknown-model estimator for every model."""
    handler, savings, cost = _rig(tmp_path, with_cost_tracker=False)
    assert cost is None
    _emit(handler, model)

    lifetime = savings._state["lifetime"]
    assert lifetime["total_input_cost_usd"] == pytest.approx(expected_input_usd)
    assert lifetime["cache_read_cost_usd"] == pytest.approx(expected_input_usd)
    bucket = _day_bucket(savings)
    assert bucket["total_input_cost_usd_delta"] == pytest.approx(expected_input_usd)
    assert bucket["cache_read_cost_usd_delta"] == pytest.approx(expected_input_usd)
