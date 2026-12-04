"""Budget-window rollover must fully release guessed spend (#3825 re-review).

Two float-aggregate defects in the same machinery:

* ``block`` policy: the predicate read the running non-authoritative DOLLAR
  aggregate. Subtracting expired entries from that float can leave a tiny
  positive residue (two charges of $0.0019 and $0.0025 leave 4.34e-19), so a
  budget whose window had fully expired kept refusing traffic on an empty
  ledger. The predicate is now a record count, and an emptied window zeroes
  its aggregates outright.

* ``ignore`` policy: authoritative spend was derived as
  total-minus-non-authoritative. With a $0.01 limit, an ignored charge booked
  as 0.013000000000000001 leaves the derived authoritative figure at
  0.009999999999999998 after a genuine $0.01 charge -- below the limit, so one
  more paid request was admitted against an exhausted budget. Authoritative
  spend is now accumulated directly.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta

import pytest

from headroom.proxy.budget_basis_policy import (
    BUDGET_BASIS_BLOCK,
    BUDGET_BASIS_IGNORE,
    COST_BASIS_ESTIMATED,
    PRICE_BASIS_ESTIMATED,
)
from headroom.proxy.cost import CostEntry


def _tracker(**kwargs):
    from headroom.proxy.server import CostTracker

    return CostTracker(**kwargs)


def test_expired_guessed_spend_unblocks_budget_after_rollover():
    """policy=block: once every guessed record expires, traffic flows again."""
    ct = _tracker(
        budget_limit_usd=100.0,
        budget_period="hourly",
        estimated_basis_policy=BUDGET_BASIS_BLOCK,
    )
    now = datetime.now()
    # The reviewer's probe amounts: their add/subtract cycle leaves a
    # positive 4.34e-19 residue in a float aggregate.
    ct._record_budget_cost(CostEntry(now, 0.0019, COST_BASIS_ESTIMATED, PRICE_BASIS_ESTIMATED))
    ct._record_budget_cost(CostEntry(now, 0.0025, COST_BASIS_ESTIMATED, PRICE_BASIS_ESTIMATED))

    allowed, _ = ct.check_budget()
    assert allowed is False

    old = now - timedelta(hours=2)
    ct._budget_costs = deque(entry._replace(timestamp=old) for entry in ct._budget_costs)

    allowed, remaining = ct.check_budget()
    assert allowed is True
    assert remaining == pytest.approx(100.0)
    breakdown = ct.period_cost_breakdown()
    assert breakdown["records"] == 0
    assert breakdown["non_authoritative_records"] == 0
    assert breakdown["non_authoritative_usd"] == 0.0
    assert breakdown["total_usd"] == 0.0


def test_ignored_estimate_does_not_reopen_exhausted_budget():
    """policy=ignore: authoritative spend at the exact limit still denies."""
    ct = _tracker(budget_limit_usd=0.01, estimated_basis_policy=BUDGET_BASIS_IGNORE)

    # Ignored charge: provider-reported usage priced at the unknown-model
    # guess -- 1k input + 1k output at $3/$10 per 1M books
    # 0.013000000000000001 through the fallback path.
    ct.record_tokens(
        "zz-made-up-model-3825",
        tokens_saved=0,
        tokens_sent=1_000,
        uncached_tokens=1_000,
        output_tokens=1_000,
        price_basis=PRICE_BASIS_ESTIMATED,
    )
    # Authoritative charge of exactly the $0.01 limit (fixed override price).
    ct.record_tokens(
        "gpt-4o",
        tokens_saved=0,
        tokens_sent=1_000,
        uncached_tokens=1_000,
        output_tokens=0,
        pricing=(10.0, 0.0),
        pricing_override=True,
    )

    breakdown = ct.period_cost_breakdown()
    assert breakdown["authoritative_usd"] == pytest.approx(0.01)
    allowed, remaining = ct.check_budget()
    assert allowed is False
    assert remaining == 0.0
