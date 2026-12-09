"""The built-in-table pricing warning dedup must stay bounded (SEC).

#3825 re-review: ``_warn_pricing_fallback`` deduped through a plain
``set[str]`` that retained every distinct client-supplied model name for the
life of the proxy -- a caller could grow it without bound by sending fresh
names. It now uses the same bounded ``WarnOnce`` guard as the
unknown-pricing warning beside it.
"""

from __future__ import annotations

from headroom.providers import openai as openai_module


def test_pricing_fallback_warnings_are_bounded():
    provider = openai_module.OpenAIProvider()
    cap = openai_module._MAX_WARNED_UNKNOWN_PRICING_MODELS

    for i in range(cap + 50):
        provider._warn_pricing_fallback(f"client-model-3825-{i}")

    guard = openai_module._PRICING_FALLBACK_WARNINGS
    retained = guard._keys if hasattr(guard, "_keys") else guard
    assert len(retained) <= cap
