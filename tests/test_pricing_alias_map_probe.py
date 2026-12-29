"""The gateway alias map is part of pricing resolution, not an estimate-only path.

#3825 re-review: ``estimate_cost`` resolves ``HEADROOM_MODEL_ALIAS_MAP``
through ``resolve_litellm_model``, but the OpenAI provider's provenance probe
(``get_model_pricing``) used a different candidate list that never consulted
the map. A gateway alias pointing at a catalog-priced model therefore priced
successfully in the ledger while the probe stamped the record as the
unknown-model guess -- and the ``block``/``ignore`` budget policies then acted
on that stamp. These tests pin the probe to the same resolution the cost path
uses.
"""

from __future__ import annotations

import json

import pytest

from headroom.proxy.budget_basis_policy import PRICE_BASIS_MEASURED
from tests._dotenv import (
    autouse_apply_env,
    importorskip_no_env_leak,
    load_env_overrides,
)

_env_overrides = load_env_overrides()
apply_dotenv = autouse_apply_env(_env_overrides)

importorskip_no_env_leak("litellm")

ALIAS_MAP = {"private-chat": "gpt-4o"}


def test_get_model_pricing_resolves_gateway_alias(monkeypatch):
    """The probe finds the aliased model's catalog pricing."""
    monkeypatch.setenv("HEADROOM_MODEL_ALIAS_MAP", json.dumps(ALIAS_MAP))

    from headroom.pricing.litellm_pricing import get_model_pricing

    aliased = get_model_pricing("private-chat")
    direct = get_model_pricing("gpt-4o")
    assert aliased is not None
    assert (aliased.input_cost_per_1m, aliased.output_cost_per_1m) == (
        direct.input_cost_per_1m,
        direct.output_cost_per_1m,
    )


def test_provider_probe_reports_aliased_model_as_measured(monkeypatch):
    """An alias to a priced model is measured provenance, not a guess."""
    monkeypatch.setenv("HEADROOM_MODEL_ALIAS_MAP", json.dumps(ALIAS_MAP))

    from headroom.providers.openai import OpenAIProvider

    provider = OpenAIProvider()
    pricing, basis = provider.resolve_pricing_for_ledger("private-chat")

    assert basis == PRICE_BASIS_MEASURED
    assert pricing == provider.resolve_pricing_for_ledger("gpt-4o")[0]
    assert pricing != pytest.approx((3.0, 10.0))
