"""Custom-base-URL outcomes must resolve pricing through the OpenAI provider.

#3825 re-review: telemetry labels OpenAI-compatible chat traffic on a custom
base URL as provider ``custom``, but no provider registers under that name and
handlers carry no ``custom_provider``, so ``_resolve_outcome_pricing``
degraded to no pricing at all and configured per-model rates were silently
ignored -- a model configured at $100/$200 per 1M booked the $0.61
unknown-model fallback for 200k input + 1k output instead of $20.20. The
request was served by the OpenAI pipeline, so its pricing lives on the OpenAI
provider; these tests pin the lookup remapping (the outcome keeps the
``custom`` label everywhere else).
"""

from __future__ import annotations

import asyncio
import json

import pytest

from headroom.proxy.budget_basis_policy import PRICE_BASIS_MEASURED
from headroom.proxy.outcome import RequestOutcome, emit_request_outcome


class _Metrics:
    async def record_request(self, **kwargs):
        pass


class _Handler:
    """Minimal funnel stub: real CostTracker plus a real OpenAI provider."""

    def __init__(self, cost_tracker, openai_provider):
        self.metrics = _Metrics()
        self.cost_tracker = cost_tracker
        self.logger = None
        self.openai_provider = openai_provider


def _tracker(**kwargs):
    from headroom.proxy.server import CostTracker

    return CostTracker(**kwargs)


def test_custom_route_books_configured_openai_pricing(monkeypatch):
    from headroom.providers.openai import OpenAIProvider

    monkeypatch.setenv(
        "HEADROOM_MODEL_LIMITS",
        json.dumps({"openai": {"pricing": {"private-chat": [100, 200]}}}),
    )
    tracker = _tracker(budget_limit_usd=10.0)
    handler = _Handler(tracker, OpenAIProvider())
    assert handler.openai_provider.resolve_pricing_for_ledger("private-chat") == (
        (100.0, 200.0),
        PRICE_BASIS_MEASURED,
    )

    asyncio.run(
        emit_request_outcome(
            handler,
            RequestOutcome(
                request_id="custom-route-3825",
                tokens_saved=0,
                attempted_input_tokens=200_000,
                provider="custom",
                model="private-chat",
                original_tokens=200_000,
                optimized_tokens=200_000,
                provider_input_tokens=200_000,
                uncached_input_tokens=200_000,
                cache_read_tokens=0,
                output_tokens=1_000,
            ),
        )
    )

    basis = tracker.stats()["budget_basis"]
    # 200k input at $100/1M + 1k output at $200/1M, not the $0.61 fallback.
    assert basis["total_usd"] == pytest.approx(20.20)
    assert basis["price_estimated_records"] == 0
    assert tracker.check_budget() == (False, 0.0)
