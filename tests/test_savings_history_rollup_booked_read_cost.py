"""History rollups must diff booked cache-read dollars, never reprice them.

#3825 re-review: checkpoints persisted cumulative input dollars and
cache-read tokens but not cache-read dollars, so ``_build_rollup``
reconstructed the read component at the CURRENT estimator's rate. When the
unknown-model fallback basis moved (reads at the full $3.00/M input rate
became 0.5x, $1.50/M), a pre-upgrade interval's persisted $3.00 total stayed
while its cached component was recomputed as $1.50 -- fully cached traffic
showed uncached spend it never had.

Checkpoints now persist the cumulative cache-read dollars booked at request
time and the rollup diffs them. A checkpoint written before that figure
existed cannot be diffed on the booking basis, so its interval reports the
read cost as unknown (None) instead of a reconstruction.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from headroom.proxy.savings_tracker import SavingsTracker

MODEL = "zz-made-up-model-3825"  # unknown to every price source


def _entry(timestamp: str, *, reads: int, total_cost: float, read_cost: float | None = None):
    entry = {
        "timestamp": timestamp,
        "provider": "openai",
        "model": MODEL,
        "agent": "",
        "total_tokens_saved": 0,
        "compression_savings_usd": 0.0,
        "cache_read_tokens": reads,
        "cache_savings_usd": 0.0,
        "total_input_tokens": reads,
        "total_input_cost_usd": total_cost,
        "output_tokens_saved": 0,
        "output_tokens": 0,
        "output_savings_usd": 0.0,
        "tool_tokens_saved": 0,
        "tool_schema_savings_usd": 0.0,
        "total_output_cost_usd": 0.0,
    }
    if read_cost is not None:
        entry["cache_read_cost_usd"] = read_cost
    return entry


def _rollup(history):
    tracker = SavingsTracker(stateless=True)
    return tracker._build_rollup(history, "day")


def test_rollup_uses_booked_read_dollars_not_current_rates():
    """Booked at the old $3.00/M basis, the split survives the basis change."""
    history = [
        _entry("2026-03-27T09:00:00+00:00", reads=500_000, total_cost=1.50, read_cost=1.50),
        _entry("2026-03-27T10:00:00+00:00", reads=1_000_000, total_cost=3.00, read_cost=3.00),
    ]

    (bucket,) = _rollup(history)
    assert bucket["cache_read_tokens_delta"] == 1_000_000
    assert bucket["total_input_cost_usd_delta"] == pytest.approx(3.00)
    # Diffed from the booked figure: $3.00, not the $1.50 the current
    # fallback basis (0.5 x $3.00) would reconstruct for the same reads.
    assert bucket["cache_read_cost_usd_delta"] == pytest.approx(3.00)


def test_rollup_reports_legacy_checkpoint_read_cost_as_unknown():
    """Pre-persistence checkpoints: read cost is None, never a reconstruction."""
    history = [
        _entry("2026-03-27T09:00:00+00:00", reads=500_000, total_cost=1.50),
        _entry("2026-03-27T10:00:00+00:00", reads=1_000_000, total_cost=3.00),
    ]

    (bucket,) = _rollup(history)
    assert bucket["cache_read_tokens_delta"] == 1_000_000
    assert bucket["total_input_cost_usd_delta"] == pytest.approx(3.00)
    assert bucket["cache_read_cost_usd_delta"] is None


def test_rollup_mixed_history_marks_only_the_boundary_intervals_unknown():
    """Legacy -> booked: the first diffable interval prices from booked dollars."""
    history = [
        _entry("2026-03-27T09:00:00+00:00", reads=500_000, total_cost=1.50),
        _entry("2026-03-28T09:00:00+00:00", reads=1_000_000, total_cost=3.00, read_cost=3.00),
        _entry("2026-03-29T09:00:00+00:00", reads=1_500_000, total_cost=4.50, read_cost=4.50),
    ]

    buckets = _rollup(history)
    assert len(buckets) == 3
    assert buckets[0]["cache_read_cost_usd_delta"] is None  # legacy interval
    assert buckets[1]["cache_read_cost_usd_delta"] is None  # no booked predecessor
    assert buckets[2]["cache_read_cost_usd_delta"] == pytest.approx(1.50)


def test_record_request_persists_booked_cache_read_dollars(tmp_path):
    """New checkpoints carry the cumulative cache-read dollars they booked."""
    path = tmp_path / "proxy_savings.json"
    tracker = SavingsTracker(path=str(path))
    tracker.record_request(
        provider="openai",
        model=MODEL,
        input_tokens=1_000_000,
        tokens_saved=0,
        cache_read_tokens=1_000_000,
    )

    history = json.loads(Path(path).read_text())["history"]
    assert history, "expected a history checkpoint for the cached request"
    # Unknown model: reads booked at 0.5 x $3.00/M = $1.50 for 1M reads.
    assert history[-1]["cache_read_cost_usd"] == pytest.approx(1.50)
