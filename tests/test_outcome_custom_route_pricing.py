"""Custom-base-URL outcomes must resolve pricing through the OpenAI provider.

#3825 re-review: telemetry labels OpenAI-compatible chat traffic on a custom
base URL as provider ``custom``, but no provider registers under that name and
handlers carry no ``custom_provider``, so ``_resolve_outcome_pricing``
degraded to no pricing at all and configured per-model rates were silently
ignored -- a model configured at $100/$200 per 1M booked the $0.61
unknown-model fallback for 200k input + 1k output instead of $20.20. The
request was served by the OpenAI pipeline, so its pricing lives on the OpenAI
provider; these tests pin the lookup remapping (the outcome keeps the
``custom`` label everywhere else). The remap is scoped, not blanket: an
unconfigured private model (``gpt-4-local``) must book the OpenAI
family-prefix guess as estimated, not authoritative, while explicit
overrides and actual catalog pricing stay measured (#3825 re-review).
"""

from __future__ import annotations

import asyncio
import json

import pytest

from headroom.proxy.budget_basis_policy import PRICE_BASIS_ESTIMATED, PRICE_BASIS_MEASURED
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


def test_custom_route_unconfigured_model_prefix_guess_is_estimated(monkeypatch):
    """An unconfigured custom model must not book the family-prefix guess.

    #3825 re-review: ``gpt-4-local`` is a private OpenAI-compatible model
    with no override and no LiteLLM entry, so the OpenAI provider's $30/$60
    ``gpt-4*`` prefix guess is a guess about a model that is not gpt-4, not
    a price for it. The funnel still books the $3.06 figure (100k input +
    1k output at the guessed rate) so the spend stays visible, but stamped
    estimated: under ``estimated_basis_policy=ignore`` it contributes zero
    authoritative spend and the $1 budget stays open.
    """
    from headroom.providers.openai import OpenAIProvider

    monkeypatch.delenv("HEADROOM_MODEL_LIMITS", raising=False)
    tracker = _tracker(budget_limit_usd=1.0, estimated_basis_policy="ignore")
    handler = _Handler(tracker, OpenAIProvider())

    asyncio.run(
        emit_request_outcome(
            handler,
            RequestOutcome(
                request_id="custom-unconfigured-3825",
                tokens_saved=0,
                attempted_input_tokens=100_000,
                provider="custom",
                model="gpt-4-local",
                original_tokens=100_000,
                optimized_tokens=100_000,
                provider_input_tokens=100_000,
                uncached_input_tokens=100_000,
                cache_read_tokens=0,
                output_tokens=1_000,
            ),
        )
    )

    basis = tracker.stats()["budget_basis"]
    # 100k input at $30/1M + 1k output at $60/1M, booked but price-estimated.
    assert basis["total_usd"] == pytest.approx(3.06)
    assert basis["authoritative_usd"] == pytest.approx(0.0)
    assert basis["price_estimated_records"] == 1
    assert tracker.check_budget() == (True, 1.0)
    # The custom-route lookup itself stamps the guess estimated.
    assert handler.openai_provider.resolve_pricing_for_custom_route("gpt-4-local") == (
        (30.0, 60.0),
        PRICE_BASIS_ESTIMATED,
    )


def _emit_custom_unconfigured(tracker):
    from headroom.providers.openai import OpenAIProvider

    handler = _Handler(tracker, OpenAIProvider())
    asyncio.run(
        emit_request_outcome(
            handler,
            RequestOutcome(
                request_id="custom-unconfigured-denial-3825",
                tokens_saved=0,
                attempted_input_tokens=100_000,
                provider="custom",
                model="gpt-4-local",
                original_tokens=100_000,
                optimized_tokens=100_000,
                provider_input_tokens=100_000,
                uncached_input_tokens=100_000,
                cache_read_tokens=0,
                output_tokens=1_000,
            ),
        )
    )


def test_custom_route_block_denial_names_estimated_pricing(monkeypatch):
    """policy=block: the refusal must not claim the unknown-model default.

    #3825 re-review: ``gpt-4-local`` books $3.06 at the $30/$60 family
    estimate, but the block refusal said the charge "was priced at the
    unknown-model default guess" -- a rate that would have booked $0.31.
    The denial has to describe the charge as estimated pricing, which is
    what the ledger actually knows.
    """
    monkeypatch.delenv("HEADROOM_MODEL_LIMITS", raising=False)
    tracker = _tracker(budget_limit_usd=100.0, estimated_basis_policy="block")
    _emit_custom_unconfigured(tracker)

    basis = tracker.stats()["budget_basis"]
    assert basis["total_usd"] == pytest.approx(3.06)
    assert tracker.check_budget() == (False, 0.0)
    detail = tracker.budget_denial_detail()
    assert "$3.0600" in detail
    assert "estimated pricing" in detail
    assert "unknown-model default" not in detail


def test_custom_route_count_denial_names_estimated_pricing(monkeypatch):
    """policy=count: the budget-exceeded detail gets the same wording.

    Both denial paths share the price-estimated aggregate, so both must
    describe it as estimated pricing rather than naming one specific
    fallback rate the charge may not have used.
    """
    monkeypatch.delenv("HEADROOM_MODEL_LIMITS", raising=False)
    tracker = _tracker(budget_limit_usd=1.0)  # default policy is count
    _emit_custom_unconfigured(tracker)

    assert tracker.check_budget() == (False, 0.0)
    detail = tracker.budget_denial_detail()
    assert "$3.0600" in detail
    assert "estimated pricing" in detail
    assert "unknown-model default" not in detail


def test_custom_route_catalog_model_stays_measured():
    """Actual catalog pricing on the custom route stays authoritative.

    The re-stamping above is scoped to guesses: a model LiteLLM actually
    prices (``gpt-4o`` at $2.50/$10) still books measured through the same
    funnel, so the budget enforces against it.
    """
    from headroom.providers.openai import OpenAIProvider

    tracker = _tracker(budget_limit_usd=10.0, estimated_basis_policy="ignore")
    handler = _Handler(tracker, OpenAIProvider())
    assert handler.openai_provider.resolve_pricing_for_custom_route("gpt-4o") == (
        (2.5, 10.0),
        PRICE_BASIS_MEASURED,
    )

    asyncio.run(
        emit_request_outcome(
            handler,
            RequestOutcome(
                request_id="custom-catalog-3825",
                tokens_saved=0,
                attempted_input_tokens=100_000,
                provider="custom",
                model="gpt-4o",
                original_tokens=100_000,
                optimized_tokens=100_000,
                provider_input_tokens=100_000,
                uncached_input_tokens=100_000,
                cache_read_tokens=0,
                output_tokens=1_000,
            ),
        )
    )

    basis = tracker.stats()["budget_basis"]
    # 100k input at $2.50/1M + 1k output at $10/1M, authoritative.
    assert basis["total_usd"] == pytest.approx(0.26)
    assert basis["authoritative_usd"] == pytest.approx(0.26)
    assert basis["price_estimated_records"] == 0
    assert tracker.check_budget() == (True, pytest.approx(9.74))
