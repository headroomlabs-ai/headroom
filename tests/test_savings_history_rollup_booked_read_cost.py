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


def _rollup(history, baseline_tokens=0):
    tracker = SavingsTracker(stateless=True)
    return tracker._build_rollup(history, "day", cache_read_cost_baseline_tokens=baseline_tokens)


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


def test_rollup_first_retained_checkpoint_with_legacy_reads_is_unknown():
    """Retention dropped the legacy checkpoints: the first retained bucket
    must not present pre-upgrade cache spend as uncached.

    The proxy held $3.00 of fully cached legacy spend (1M reads, booked
    before cache-read dollars were persisted) plus $2.00 of new cached
    spend. Once the legacy checkpoints age out, the first retained
    checkpoint carries $5.00 of lifetime input cost but only $2.00 of
    booked read cost; reporting that $2.00 as the bucket's whole read cost
    would make the $3.00 look uncached.
    """
    history = [
        _entry("2026-03-28T09:00:00+00:00", reads=2_000_000, total_cost=5.00, read_cost=2.00),
        _entry("2026-03-29T09:00:00+00:00", reads=3_000_000, total_cost=7.00, read_cost=3.00),
    ]

    buckets = _rollup(history, baseline_tokens=1_000_000)
    assert len(buckets) == 2
    assert buckets[0]["total_input_cost_usd_delta"] == pytest.approx(5.00)
    assert buckets[0]["cache_read_cost_usd_delta"] is None
    # The next interval diffs two covered checkpoints, so it stays priced.
    assert buckets[1]["total_input_cost_usd_delta"] == pytest.approx(2.00)
    assert buckets[1]["cache_read_cost_usd_delta"] == pytest.approx(1.00)


def test_rollup_unprovable_coverage_first_bucket_is_unknown():
    """A state that cannot prove coverage reports unknown, not a guess."""
    history = [
        _entry("2026-03-28T09:00:00+00:00", reads=2_000_000, total_cost=5.00, read_cost=2.00),
        _entry("2026-03-29T09:00:00+00:00", reads=3_000_000, total_cost=7.00, read_cost=3.00),
    ]

    buckets = _rollup(history, baseline_tokens=None)
    assert buckets[0]["cache_read_cost_usd_delta"] is None
    assert buckets[1]["cache_read_cost_usd_delta"] == pytest.approx(1.00)


def _legacy_state_file(path: Path) -> None:
    """Pre-persistence state: $3.00 of fully cached legacy spend, 1M reads
    booked at the old $3.00/M basis, no booked cache-read dollars yet."""
    path.write_text(
        json.dumps(
            {
                "schema_version": 6,
                "lifetime": {
                    "requests": 1,
                    "tokens_saved": 0,
                    "compression_savings_usd": 0.0,
                    "tool_tokens_saved": 0,
                    "tool_schema_savings_usd": 0.0,
                    "cache_read_tokens": 1_000_000,
                    "cache_savings_usd": 0.0,
                    "total_input_tokens": 1_000_000,
                    "total_input_cost_usd": 3.00,
                    "output_tokens_saved": 0,
                    "output_savings_usd": 0.0,
                    "output_tokens": 0,
                    "total_output_cost_usd": 0.0,
                },
                "history": [
                    _entry("2026-03-27T09:00:00+00:00", reads=1_000_000, total_cost=3.00),
                ],
            }
        ),
        encoding="utf-8",
    )


def test_retention_after_legacy_upgrade_keeps_first_bucket_read_cost_unknown(tmp_path):
    """Upgrade + retention end to end: the $3.00 legacy spend never reads
    as uncached, and later covered deltas stay priced.

    Loading the legacy state derives the coverage baseline (1M reads) from
    the legacy history. Two new 1M-read requests then book $1.50 of read
    cost each at the current 0.5 x $3.00/M basis. Once retention drops the
    legacy checkpoint, the first retained bucket carries the whole $4.50
    input bill but only $1.50 of booked read cost: unknown, not $1.50.
    The next bucket diffs two covered checkpoints: $1.50, priced.
    """
    path = tmp_path / "proxy_savings.json"
    _legacy_state_file(path)
    tracker = SavingsTracker(path=str(path))
    assert tracker.snapshot()["lifetime"].get("cache_read_cost_baseline_tokens") == 1_000_000

    for day in ("2026-03-28T09:00:00+00:00", "2026-03-29T09:00:00+00:00"):
        tracker.record_request(
            provider="openai",
            model=MODEL,
            input_tokens=1_000_000,
            tokens_saved=0,
            cache_read_tokens=1_000_000,
            timestamp=day,
        )

    tracker._max_history_points = 2
    tracker._trim_history_locked()
    assert len(tracker.snapshot()["history"]) == 2

    buckets = tracker.history_response()["series"]["daily"]
    assert len(buckets) == 2
    assert buckets[0]["total_input_cost_usd_delta"] == pytest.approx(4.50)
    assert buckets[0]["cache_read_cost_usd_delta"] is None
    assert buckets[1]["total_input_cost_usd_delta"] == pytest.approx(1.50)
    assert buckets[1]["cache_read_cost_usd_delta"] == pytest.approx(1.50)

    # The baseline survives a save/load round-trip: a restart must not
    # re-expose the $3.00 as uncached.
    reloaded = SavingsTracker(path=str(path))
    assert reloaded.snapshot()["lifetime"].get("cache_read_cost_baseline_tokens") == 1_000_000
    reloaded._max_history_points = 2
    reloaded._trim_history_locked()
    reloaded_buckets = reloaded.history_response()["series"]["daily"]
    assert len(reloaded_buckets) == 2
    assert reloaded_buckets[0]["cache_read_cost_usd_delta"] is None
    assert reloaded_buckets[1]["cache_read_cost_usd_delta"] == pytest.approx(1.50)
