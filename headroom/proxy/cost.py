"""Cost tracking and budget management for the Headroom proxy.

Contains the CostTracker class and cost-related helper functions
for prefix cache statistics, cost merging, and session summaries.

Extracted from server.py for maintainability.
"""

from __future__ import annotations

import importlib.util
import logging
import math
from collections import deque
from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, NamedTuple

from headroom.cache_economics import CACHE_ECONOMICS as _CACHE_ECONOMICS
from headroom.log_safety import WarnOnce, describe_exception, safe_id
from headroom.offline import pin_litellm_cost_map_local
from headroom.proxy.budget_basis_policy import (
    BUDGET_BASIS_BLOCK,
    BUDGET_BASIS_IGNORE,
    COST_BASIS_ESTIMATED,
    COST_BASIS_MEASURED,
    DEFAULT_POLICY,
    ENV_VAR,
    PRICE_BASIS_ESTIMATED,
    PRICE_BASIS_MEASURED,
    resolve_estimated_basis_policy,
)
from headroom.proxy.modes import PROXY_MODE_CACHE
from headroom.proxy.persistent_metrics import (
    MAX_TRACKED_MODELS,
    OTHER_MODEL,
    OTHER_PASSTHROUGH_MODEL,
    bounded_model_key,
)

if TYPE_CHECKING:
    from headroom.proxy.prometheus_metrics import PrometheusMetrics

LITELLM_AVAILABLE = importlib.util.find_spec("litellm") is not None
litellm: Any | None = None


def _get_litellm_module() -> Any | None:
    """Import LiteLLM only when pricing data is actually requested."""
    global litellm

    if not LITELLM_AVAILABLE:
        return None
    if litellm is not None:
        return litellm

    try:
        pin_litellm_cost_map_local()
        import litellm as imported_litellm
    except ImportError:
        return None

    litellm = imported_litellm
    return litellm


logger = logging.getLogger("headroom.proxy")

# Unknown-model default pricing, USD per 1M tokens. Last resort ONLY: used
# when LiteLLM can't price a model and the caller supplied no
# provider-resolved pricing (#3732). This is the one generic fallback
# selection every mode shares: it mirrors
# ``GENERIC_FALLBACK_PRICING_PER_1M`` in ``proxy/savings_tracker.py``,
# which history derives when no ledger booked the request, so the
# ledger, the cost card, savings, and history all price an unknown
# model from one pair (#3825). Mirrors
# ``OpenAIProvider._UNKNOWN_OPENAI_DEFAULT["pricing"]``; every entry booked
# at this price is stamped PRICE_BASIS_ESTIMATED, never as a real lookup.
_UNKNOWN_MODEL_DEFAULT_PRICING_PER_1M = (3.00, 10.00)


def _fallback_cost_usd(
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int,
    cache_write_tokens: int,
    pricing_per_1m: tuple[float, float],
) -> float:
    """Cost from per-1M (input, output) prices when LiteLLM can't price a model.

    Mirrors the OpenAI cache convention the default pricing belongs to: cache
    reads at a 50% discount, cache writes at list (an inferred write is
    already zeroed by the caller via ``cache_write_tokens``). A guess, but a
    recorded-and-labelled one (#3825) beats silently booking $0, which left
    the budget unable to trip on unpriced models.
    """
    input_per_1m, output_per_1m = pricing_per_1m
    read = max(0, cache_read_tokens)
    write = max(0, cache_write_tokens)
    uncached = max(0, input_tokens - read - write)
    prompt_cost = ((uncached + write) + 0.5 * read) * input_per_1m / 1_000_000
    return prompt_cost + max(0, output_tokens) * output_per_1m / 1_000_000


# Pricing-lookup warnings are emitted on the per-request cost path, so an
# unresolvable model (a custom / OpenAI-compatible name LiteLLM can't price,
# e.g. glm-5.2) floods proxy.log with an identical WARNING every single request
# (#2504). Each (lookup, model) pair warns once; model names come from clients,
# so WarnOnce also caps how many distinct models can warn.
_pricing_warnings = WarnOnce(1024, "unpriceable models")


def _warn_pricing_once(
    lookup: str, what: str, model: str, exc: BaseException | None = None
) -> None:
    """Warn once per ``(lookup, model)`` that pricing failed, payload-safe.

    A pricing backend's exception can quote provider responses or credentials,
    so only :func:`describe_exception` (types and code locations) is logged, at
    every level.
    """
    if not _pricing_warnings.first((lookup, model), logger):
        return
    if exc is None:
        logger.warning("%s for model %s", what, safe_id(model))
    else:
        logger.warning("%s for model %s: %s", what, safe_id(model), describe_exception(exc))


# A route whose responses never carry a usage breakdown hits the estimated-basis
# fallback on *every* request, so the warning is deduped per model for the same
# reason pricing warnings are (#2504): one line per model per process, not one
# per request. The distinction stays permanently visible in /stats regardless.
_warned_estimated_basis_models: set[str] = set()


def _warn_estimated_basis_once(model: str) -> None:
    """Warn the first time ``model`` books a cost against Headroom's estimate."""
    # Process-wide cap: the set outlives any one tracker (reset_runtime), so the
    # per-tracker key bound alone does not limit it.
    if model in _warned_estimated_basis_models or (
        len(_warned_estimated_basis_models) >= MAX_TRACKED_MODELS
    ):
        return
    _warned_estimated_basis_models.add(model)
    logger.warning(
        "budget basis estimated: no usage breakdown from provider for %s — "
        "input cost booked from Headroom's own token count",
        model,
    )


class CostEntry(NamedTuple):
    """One booked cost, with the provenance of the input count behind it.

    ``basis`` is :data:`~headroom.proxy.budget_basis_policy.COST_BASIS_MEASURED`
    when the provider reported a usage breakdown, and ``COST_BASIS_ESTIMATED``
    when it didn't and Headroom's own ``tokens_sent`` stood in for the input
    count. Budget enforcement is a hard control, so the two must stay separable
    in the ledger rather than collapsing into an undifferentiated dollar figure.

    ``price_basis`` is the independent second dimension (#3732): whether the
    *price* the cost was computed at came from a real lookup
    (:data:`~headroom.proxy.budget_basis_policy.PRICE_BASIS_MEASURED`) or from
    the unknown-model default guess
    (:data:`~headroom.proxy.budget_basis_policy.PRICE_BASIS_ESTIMATED`). A
    record may carry provider-reported usage priced at a guessed default; the
    two provenances are reported separately and a record is non-authoritative
    for budget purposes when either one is estimated.
    """

    timestamp: datetime
    cost_usd: float
    basis: str
    price_basis: str = PRICE_BASIS_MEASURED


# Provider-specific cache discount multipliers (what fraction of input price).
# Fallback only: the per-model LiteLLM catalog
# (cache_read_input_token_cost / cache_creation_input_token_cost) is the primary
# source for cache economics, and these ratios stand in when a model publishes
# no cache pricing. Hardcoded ratios go stale per model and per context tier
# (Anthropic's >200k rates differ), so they are never preferred over the catalog.


def _long_context_threshold(model: str) -> int:
    """Billed-prompt size above which ``model`` pays its long-context rates.

    Delegates to :func:`headroom.pricing.counterfactual.long_context_threshold`,
    which reads the model's own tier from the catalog (Haiku 5.5: 100K, Sonnet
    4.5: 200K). Imported at call time, like ``_get_cache_prices``: importing
    ``headroom.pricing`` pulls in litellm (~4s) and this module is on the
    proxy's startup path. Falls back to 200K if the lookup fails.
    """
    try:
        from headroom.pricing.counterfactual import long_context_threshold

        return long_context_threshold(model)
    except Exception:
        return 200_000


def _bucket_by_cache_mix(
    tokens: int,
    *,
    cache_read_tokens: int,
    cache_write_tokens: int,
    uncached_tokens: int,
    cache_write_5m_tokens: int = 0,
    cache_write_1h_tokens: int = 0,
    # A plain string, not a `Region`, so this module keeps its module-scope
    # imports free of `headroom.pricing` — that package eagerly imports litellm
    # (~4s) and `cost.py` is on the proxy's startup path. `Region` is a str
    # enum, so the value round-trips exactly.
    region: str = "prefix",
) -> tuple[float, float, float, float]:
    """Split ``tokens`` into (read, write_5m, write_1h, list) shares.

    Thin adapter over :func:`headroom.pricing.counterfactual.split_tokens`, kept
    so this module's call sites read the way they always have. Two behaviours
    changed with the move, both of which move money:

    * ``Region.PREFIX`` now fills the READ bucket first rather than pro-rata.
      Tool schemas sit ahead of every cache breakpoint, so on a warm turn they
      are entirely a cache read; a proportional split handed them a slice of the
      1.25x write bucket they would never have occupied, pricing them ~2x high.
    * Writes are split by TTL. The 1h bucket bills at 2.00x base against the 5m
      bucket's 1.25x, and collapsing them charged every 1h write the 5m rate.

    Callers choose the region, because the two savings layers live in different
    parts of the request — see the call sites in ``record_tokens``.

    A request with no billed input breakdown falls back to list for the whole
    amount, exactly as before.
    """
    from headroom.pricing.counterfactual import CacheMix, Region, split_tokens

    split = split_tokens(
        tokens,
        CacheMix.from_usage(
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            cache_write_5m_tokens=cache_write_5m_tokens,
            cache_write_1h_tokens=cache_write_1h_tokens,
            uncached_input_tokens=uncached_tokens,
        ),
        Region(region),
    )
    return split.read, split.write_5m, split.write_1h, split.uncached


def _summarize_transforms(transforms: list[str]) -> str:
    """Collapse repeated transforms into counted summary.

    e.g. ['router:excluded:tool', 'router:excluded:tool', 'read_lifecycle:stale']
      → 'router:excluded:tool*2 read_lifecycle:stale'
    """
    if not transforms:
        return "none"
    counts: dict[str, int] = {}
    for t in transforms:
        counts[t] = counts.get(t, 0) + 1
    parts = [f"{k}*{v}" if v > 1 else k for k, v in counts.items()]
    return " ".join(parts)


def header_safe_transforms(transforms: list[str]) -> list[str]:
    """Strip enriched detail so each tag is safe in the comma-joined header.

    ``x-headroom-transforms`` is built as ``",".join(transforms_applied)``, so a
    tag must not itself contain a comma or the header can't be split back into
    tags. The enriched ``read_lifecycle:<state>:<path>`` and
    ``smart_crush:<n>:<names>`` tags carry comma-bearing detail (file paths may
    contain commas; tool-name lists are comma-separated), so collapse them back
    to their legacy counter shape for the header. Full detail stays in the
    structured ``transforms_applied`` list (dashboards, request logs, the
    desktop activity feed) — only the opaque header is normalized.
    """
    safe: list[str] = []
    for t in transforms:
        if t.startswith("smart_crush:"):
            parts = t.split(":")
            safe.append(f"smart_crush:{parts[1]}" if len(parts) >= 2 else t)
        elif t.startswith("read_lifecycle:"):
            parts = t.split(":")
            safe.append(f"read_lifecycle:{parts[1]}" if len(parts) >= 2 else t)
        else:
            safe.append(t)
    return safe


def build_prefix_cache_stats(
    metrics: PrometheusMetrics,
    cost_tracker: CostTracker | None,
) -> dict:
    """Build provider-aware prefix cache statistics for the dashboard."""
    by_provider: dict[str, dict[str, Any]] = {}
    totals: dict[str, Any] = {
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "cache_write_5m_tokens": 0,
        "cache_write_1h_tokens": 0,
        "cache_write_5m_requests": 0,
        "cache_write_1h_requests": 0,
        "uncached_input_tokens": 0,
        # New-input basis, from the metrics object rather than the per-provider
        # cache rows: its cohort is "newly billed input", which is not the
        # cache-activity cohort those rows are gated on.
        "new_input_tokens": int(getattr(metrics, "new_input_tokens_total", 0) or 0),
        "new_input_saved_tokens": int(getattr(metrics, "new_input_saved_tokens_total", 0) or 0),
        "requests": 0,
        "hit_requests": 0,
        "bust_count": 0,
        "bust_write_tokens": 0,
        "savings_usd": 0.0,
        "write_premium_usd": 0.0,
    }

    for provider, pc in metrics.cache_by_provider.items():
        if pc["requests"] == 0:
            continue

        econ = _CACHE_ECONOMICS.get(provider, _CACHE_ECONOMICS["anthropic"])
        read_mult: float = econ["read_multiplier"]  # type: ignore[assignment]
        write_mult: float = econ["write_multiplier"]  # type: ignore[assignment]

        # Get the base input price per token for the most-used model on this
        # provider. Pick the provider-matching, priced model with the highest
        # token volume — not the first one recorded. A Claude Code session sends
        # both Sonnet (main loop) and Haiku (titles/subagents); breaking on the
        # first-inserted model would price all cache savings at whichever happened
        # to be seen first (e.g. Haiku's $0.80/M vs Sonnet's $3/M), skewing the
        # dashboard's savings figure ~3.75x.
        input_price_per_token = None
        # Per-token cache rates for that same model, straight from LiteLLM's
        # catalog. Preferred over the _CACHE_ECONOMICS ratios below: those are
        # hardcoded per provider and can't express a model's or context tier's
        # actual published cache rates.
        cache_prices = None
        # Whether the selected model's price is a fixed (operator/provider-
        # resolved) rate. Captured WITH the price below: the loop variable
        # ``model_name`` keeps moving after the winner is chosen, so checking
        # it after the loop tested whichever model happened to be iterated
        # last, not the highest-volume one (#3825 re-review).
        selected_is_fixed = False
        selected_price_found = False
        if cost_tracker:
            best_tokens = -1
            for model_name, tokens_sent in cost_tracker._tokens_sent_by_model.items():
                # Match model to provider
                _openai_prefixes = ("gpt", "o1", "o3", "o4")
                is_match = (
                    (provider in ("anthropic", "vertex:anthropic") and "claude" in model_name)
                    or (provider == "openai" and any(p in model_name for p in _openai_prefixes))
                    or (provider == "gemini" and "gemini" in model_name)
                    or (provider == "xai" and "grok" in model_name)
                    or (provider == "bedrock" and "claude" in model_name)
                )
                if is_match and tokens_sent > best_tokens:
                    price_per_1m = cost_tracker._get_list_price(model_name)
                    # An explicit $0 selection is a price, not an absence:
                    # a truthiness check here discarded the highest-volume
                    # model whenever its configured list price was zero and
                    # priced its cache reads at the next model's rate
                    # (#3825 re-review).
                    if price_per_1m is not None:
                        input_price_per_token = price_per_1m / 1_000_000
                        selected_price_found = True
                        selected_is_fixed = model_name in getattr(
                            cost_tracker, "_fixed_pricing_by_model", {}
                        )
                        try:
                            from headroom.pricing.counterfactual import resolve_rates

                            cache_prices = resolve_rates(model_name)
                        except Exception as e:
                            _warn_pricing_once(
                                "cache_rates", "Failed to resolve cache rates", model_name, e
                            )
                            cache_prices = None
                        best_tokens = tokens_sent

        # Catalog rates win; the provider ratio table is the fallback for a model
        # that publishes no cache pricing.
        pricing_source = "provider_default"
        if selected_price_found and selected_is_fixed:
            # The selected price is a fixed (operator/provider-resolved) rate,
            # not the catalog's, so the ratios must come from the same source:
            # booking prices a fixed rate's cache reads at 50% and writes at
            # list (``_get_cache_prices``). Pairing the fixed rate with the
            # catalog's native ratios instead (GPT-5's 90% read discount)
            # overstated the dollars saved against what the ledger booked
            # (#3825 re-review).
            read_mult = 0.5
            write_mult = 1.0
            pricing_source = "provider_resolved"
        elif cache_prices and input_price_per_token:
            _cr_price = cache_prices.read
            _cw5_price = cache_prices.write_5m
            _cw1h_price = cache_prices.write_1h
            _uncached_price = cache_prices.uncached
            if _uncached_price:
                if cache_prices.read_is_catalog:
                    read_mult = _cr_price / _uncached_price
                # Blend the two write rates by the TTL mix this provider
                # actually wrote at, rather than charging every write the 5m
                # rate. Falls back to the 5m rate when nothing was written yet.
                _w1h = max(0, pc["cache_write_1h_tokens"])
                _w_all = max(0, pc["cache_write_tokens"])
                _w5 = max(0, _w_all - _w1h)
                _w_cost = _w5 * _cw5_price + _w1h * _cw1h_price
                _blended_write = (_w_cost / _w_all) if _w_all > 0 else _cw5_price
                if cache_prices.write_is_catalog:
                    write_mult = _blended_write / _uncached_price
                if cache_prices.read_is_catalog and (cache_prices.write_is_catalog or not _w_all):
                    pricing_source = "catalog"
                elif cache_prices.read_is_catalog or cache_prices.write_is_catalog:
                    pricing_source = "mixed"

        # Calculate savings:
        # Cache reads save (1.0 - read_mult) per token vs uncached input price.
        # Cache write premium stays visible as its own gross field, and net
        # savings subtract it so the dashboard reflects billed cache impact.
        read_tokens: int = pc["cache_read_tokens"]  # type: ignore[assignment]
        write_tokens: int = pc["cache_write_tokens"]  # type: ignore[assignment]
        write_5m_tokens: int = pc["cache_write_5m_tokens"]  # type: ignore[assignment]
        write_1h_tokens: int = pc["cache_write_1h_tokens"]  # type: ignore[assignment]
        write_5m_requests: int = pc["cache_write_5m_requests"]  # type: ignore[assignment]
        write_1h_requests: int = pc["cache_write_1h_requests"]  # type: ignore[assignment]
        savings_usd = 0.0
        write_premium_usd = 0.0

        if selected_price_found:
            # Savings from reads: tokens * price * (1.0 - read_multiplier).
            # A selected $0 price lands here too and books exactly $0.
            savings_usd = read_tokens * input_price_per_token * (1.0 - read_mult)
            # Write premium is reported separately and subtracted from net savings.
            if write_mult > 1.0:
                write_premium_usd = write_tokens * input_price_per_token * (write_mult - 1.0)

        # Token-level hit rate: what % of total input tokens were served from cache?
        # This is more meaningful than request-level (binary "had any cache read").
        uncached_tokens: int = pc["uncached_input_tokens"]  # type: ignore[assignment]
        total_input = read_tokens + write_tokens + uncached_tokens
        hit_rate = round(read_tokens / total_input * 100, 1) if total_input > 0 else 0
        request_hit_rate = (
            round(pc["hit_requests"] / pc["requests"] * 100, 1) if pc["requests"] > 0 else 0
        )

        provider_stats: dict[str, Any] = {
            "cache_read_tokens": read_tokens,
            "cache_write_tokens": write_tokens,
            "cache_write_5m_tokens": write_5m_tokens,
            "cache_write_1h_tokens": write_1h_tokens,
            "cache_write_5m_requests": write_5m_requests,
            "cache_write_1h_requests": write_1h_requests,
            "uncached_input_tokens": uncached_tokens,
            "requests": pc["requests"],
            "hit_requests": pc["hit_requests"],
            "hit_rate": hit_rate,
            "request_hit_rate": request_hit_rate,
            "bust_count": pc["bust_count"],
            "bust_write_tokens": pc["bust_write_tokens"],
            "read_discount": f"{(1.0 - read_mult) * 100:.0f}%",
            "write_premium": f"{(write_mult - 1.0) * 100:.0f}%" if write_mult > 1.0 else "none",
            "savings_usd": round(savings_usd, 4),
            "write_premium_usd": round(write_premium_usd, 4),
            "net_savings_usd": round(savings_usd - write_premium_usd, 4),
            "cache_pricing_source": pricing_source,
            "label": str(econ["label"]),
            "observed_ttl_buckets": {
                "5m": {
                    "tokens": write_5m_tokens,
                    "requests": write_5m_requests,
                },
                "1h": {
                    "tokens": write_1h_tokens,
                    "requests": write_1h_requests,
                },
            },
        }
        total_observed_ttl_tokens = write_5m_tokens + write_1h_tokens
        if total_observed_ttl_tokens > 0:
            provider_stats["observed_ttl_mix"] = {
                "5m_pct": round(write_5m_tokens / total_observed_ttl_tokens * 100, 1),
                "1h_pct": round(write_1h_tokens / total_observed_ttl_tokens * 100, 1),
                "active_buckets": [
                    bucket
                    for bucket, tokens in (("5m", write_5m_tokens), ("1h", write_1h_tokens))
                    if tokens > 0
                ],
            }
        by_provider[provider] = provider_stats

        # Accumulate totals
        totals["cache_read_tokens"] += read_tokens
        totals["cache_write_tokens"] += write_tokens
        totals["cache_write_5m_tokens"] += write_5m_tokens
        totals["cache_write_1h_tokens"] += write_1h_tokens
        totals["cache_write_5m_requests"] += write_5m_requests
        totals["cache_write_1h_requests"] += write_1h_requests
        totals["uncached_input_tokens"] += uncached_tokens
        totals["requests"] += pc["requests"]
        totals["hit_requests"] += pc["hit_requests"]
        totals["bust_count"] += pc["bust_count"]
        totals["bust_write_tokens"] += pc["bust_write_tokens"]
        totals["savings_usd"] += savings_usd
        totals["write_premium_usd"] += write_premium_usd

    totals["net_savings_usd"] = round(totals["savings_usd"] - totals["write_premium_usd"], 4)
    totals["savings_usd"] = round(totals["savings_usd"], 4)
    totals["write_premium_usd"] = round(totals["write_premium_usd"], 4)
    # Token-level hit rate across all providers
    _total_input = (
        totals["cache_read_tokens"] + totals["cache_write_tokens"] + totals["uncached_input_tokens"]
    )
    totals["hit_rate"] = (
        round(totals["cache_read_tokens"] / _total_input * 100, 1) if _total_input > 0 else 0
    )
    totals["request_hit_rate"] = (
        round(totals["hit_requests"] / totals["requests"] * 100, 1) if totals["requests"] > 0 else 0
    )
    total_observed_ttl_tokens = totals["cache_write_5m_tokens"] + totals["cache_write_1h_tokens"]
    totals["observed_ttl_buckets"] = {
        "5m": {
            "tokens": totals["cache_write_5m_tokens"],
            "requests": totals["cache_write_5m_requests"],
        },
        "1h": {
            "tokens": totals["cache_write_1h_tokens"],
            "requests": totals["cache_write_1h_requests"],
        },
    }
    totals["observed_ttl_mix"] = {
        "5m_pct": round(totals["cache_write_5m_tokens"] / total_observed_ttl_tokens * 100, 1)
        if total_observed_ttl_tokens > 0
        else 0.0,
        "1h_pct": round(totals["cache_write_1h_tokens"] / total_observed_ttl_tokens * 100, 1)
        if total_observed_ttl_tokens > 0
        else 0.0,
        "active_buckets": [
            bucket
            for bucket, tokens in (
                ("5m", totals["cache_write_5m_tokens"]),
                ("1h", totals["cache_write_1h_tokens"]),
            )
            if tokens > 0
        ],
    }

    # Cache-miss attribution (#1313): why turns that expected a prompt-cache
    # hit missed instead. Per-provider reason buckets plus an aggregate total,
    # so the dashboard can show "of N expected-cache misses, X were TTL lapses
    # vs Y prefix changes" — the signal a user needs to decide 5m vs 1h TTL.
    _miss_by_provider: dict[str, dict[str, int]] = {}
    # Holds integer counts AND float percentages (ttl_expiry_pct etc.), so the
    # value type is float — ints coerce cleanly and the counts stay whole.
    _miss_totals: dict[str, float] = {
        "ttl_expiry": 0,
        "prefix_change": 0,
        "unknown": 0,
        "total": 0,
    }
    for _provider, _reasons in metrics.cache_miss_attribution_by_provider.items():
        provider_reasons = {reason: int(count) for reason, count in _reasons.items()}
        provider_total = sum(provider_reasons.values())
        if provider_total == 0:
            continue
        provider_reasons["total"] = provider_total
        _miss_by_provider[_provider] = provider_reasons
        for reason, count in provider_reasons.items():
            if reason == "total":
                continue
            _miss_totals[reason] = _miss_totals.get(reason, 0) + count
        _miss_totals["total"] += provider_total

    # Share of misses attributable to TTL lapse vs prefix change — the headline
    # the dashboard renders. Computed against attributed (non-unknown) misses
    # so an "unknown" bucket doesn't dilute the actionable split.
    _attributed = _miss_totals["ttl_expiry"] + _miss_totals["prefix_change"]
    _miss_totals["ttl_expiry_pct"] = (
        round(_miss_totals["ttl_expiry"] / _attributed * 100, 1) if _attributed > 0 else 0.0
    )
    _miss_totals["prefix_change_pct"] = (
        round(_miss_totals["prefix_change"] / _attributed * 100, 1) if _attributed > 0 else 0.0
    )

    return {
        "by_provider": by_provider,
        "totals": totals,
        "miss_attribution": {
            "totals": _miss_totals,
            "by_provider": _miss_by_provider,
        },
        "prefix_freeze": {
            "busts_avoided": metrics.prefix_freeze_busts_avoided,
            "tokens_preserved": metrics.prefix_freeze_tokens_preserved,
            "compression_foregone_tokens": metrics.prefix_freeze_compression_foregone,
            "net_benefit_tokens": (
                metrics.prefix_freeze_tokens_preserved - metrics.prefix_freeze_compression_foregone
            ),
        },
        "compression_vs_cache": {
            "tokens_saved_by_compression": metrics.tokens_saved_total,
            "tokens_lost_to_cache_bust": metrics.cache_bust_tokens_lost,
            "cache_bust_count": metrics.cache_bust_count,
            "net_tokens": metrics.tokens_saved_total - metrics.cache_bust_tokens_lost,
            # Explicit rather than left for each consumer to re-derive: this is
            # the alerting condition (the proxy logs event=net_tokens_negative
            # on the same crossing), and a boolean in the payload is what a
            # scrape or a health check can key on without doing arithmetic.
            "net_is_negative": (metrics.tokens_saved_total - metrics.cache_bust_tokens_lost < 0),
        },
        "attribution": (
            "Prefix caching is performed by the LLM provider (Anthropic, OpenAI). "
            "Headroom reports cache stats as observed from API responses. "
            "CacheAligner and prefix freeze improve cache hit rates by stabilizing "
            "the message prefix, but baseline caching happens without Headroom. "
            "Observed TTL bucket metrics reflect provider-reported cache write usage "
            "(for example Anthropic 5m vs 1h), not configured or remaining TTL."
        ),
    }


def request_cost_usd(cost_tracker: CostTracker | None, log: Mapping[str, Any]) -> float | None:
    """Best-effort actual-cost estimate (USD) for one logged request (issue #1079).

    Prices the same input count the cost tracker bills — the provider-reported
    ``provider_input_tokens`` when the provider reported one, else the local
    post-compression ``input_tokens_optimized`` — plus ``output_tokens``, via the
    existing ``CostTracker.estimate_cost`` (LiteLLM list price). Best-effort: it
    does NOT apply cache-read/cache-write discounts. The log keeps cache read and
    write counts, but not the inferred-write flag or the 5m/1h write split that
    cache-aware pricing needs (pricing an inferred OpenAI write as a write would
    overcharge), so treat the value as a list-price estimate, not an exact bill.

    Returns ``None`` — never a fabricated number — when cost tracking is
    disabled, the entry lacks a model, input tokens or output tokens, or pricing
    is unavailable, so downstream tooling can distinguish "unknown" from "$0". A
    missing output count is unknown, not zero: pricing it as zero would publish
    an input-only figure that looks complete. Exception-isolated so a single bad
    entry never breaks the ``/stats`` payload.
    """
    if cost_tracker is None:
        return None
    model = log.get("model")
    input_tokens = log.get("provider_input_tokens") or log.get("input_tokens_optimized")
    output_tokens = log.get("output_tokens")
    if not model or input_tokens is None or output_tokens is None:
        return None
    try:
        return cost_tracker.estimate_cost(
            model=model,
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
        )
    except Exception:  # noqa: BLE001 — never break /stats on a pricing error
        return None


def merge_cost_stats(
    cost_stats: dict | None,
    cache_stats: dict,
) -> dict | None:
    """Merge compression and cache savings into cost stats.

    Each savings layer is reported separately with its own scope:
    - savings_usd: compression savings at model list price (monotonic)
    - cache_savings_usd: prefix cache discount from provider (separate)

    The dollar metric (savings_usd) remains ONLY proxy compression savings
    priced at the model's published input rate.
    Prefix cache savings stay separate because they are a provider discount,
    not token removal. This avoids the non-monotonic moving-average repricing
    bug (#83).
    """
    if cost_stats is None:
        return None

    cache_net = cache_stats.get("totals", {}).get("net_savings_usd", 0.0)
    compression_savings = cost_stats.get("savings_usd", 0.0)

    return {
        **cost_stats,
        "savings_usd": round(compression_savings, 4),
        "compression_savings_usd": round(compression_savings, 4),
        "cache_savings_usd": round(cache_net, 4),
    }


def _aggregate_mcp_events() -> dict[str, int]:
    """Aggregate compression / retrieval events written by Headroom MCP
    server instances to the cross-process shared events file.

    The Headroom MCP server (``headroom mcp serve``) records every
    ``headroom_compress`` and ``headroom_retrieve`` invocation to a
    file-locked shared log (see :func:`headroom.ccr.mcp_server._append_shared_event`).
    This helper reads that log and aggregates within the rolling window
    so the proxy's ``/stats`` can surface MCP-side work alongside the
    proxy's own HTTP-path compression numbers.

    Returns zeros for every key if the MCP SDK isn't installed, the
    shared file doesn't exist yet, or any read error occurs — the
    intent is "if there's nothing to report, report zero" so this
    helper never blocks the summary.

    Keys: ``compressions`` (count of headroom_compress calls),
    ``tokens_removed`` (sum of input_tokens-output_tokens across
    compress events), ``retrievals`` (count of headroom_retrieve
    calls — the load-bearing over-compression signal).
    """
    zero = {"compressions": 0, "tokens_removed": 0, "retrievals": 0}
    try:
        from headroom.ccr.mcp_server import _read_shared_events
    except ImportError:
        return zero

    try:
        events = _read_shared_events()
    except Exception:  # noqa: BLE001 — never break /stats on a stats-read error
        return zero

    compressions = 0
    tokens_removed = 0
    retrievals = 0
    for evt in events:
        kind = evt.get("type")
        if kind == "compress":
            compressions += 1
            in_tok = int(evt.get("input_tokens", 0) or 0)
            out_tok = int(evt.get("output_tokens", 0) or 0)
            tokens_removed += max(0, in_tok - out_tok)
        elif kind == "retrieve":
            retrievals += 1
    return {
        "compressions": compressions,
        "tokens_removed": tokens_removed,
        "retrievals": retrievals,
    }


def build_session_summary(
    proxy: Any,
    metrics: Any,
    prefix_cache_stats: dict,
    total_tokens_before: int,
) -> dict[str, Any]:
    """Build a human-readable session summary from metrics and request logs.

    This is the headline view users see first in /stats — designed to answer
    "is Headroom working?" at a glance.
    """
    # Analyze per-request compression from the logger
    compressed_requests: list[dict] = []
    uncompressed_reasons: dict[str, int] = {
        "prefix_frozen": 0,
        "too_small": 0,
        "passthrough": 0,
        "no_compressible_content": 0,
        "unknown_token_accounting": 0,
    }

    def _entry_has_number(entry: Any, attr: str) -> bool:
        value = getattr(entry, attr, None)
        return (
            isinstance(value, int | float)
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )

    def _entry_number(entry: Any, attr: str) -> int | float:
        value = getattr(entry, attr, 0)
        return value if _entry_has_number(entry, attr) else 0

    if proxy.logger:
        for entry in proxy.logger._logs:
            if entry.model and "count_tokens" in entry.model:
                uncompressed_reasons["passthrough"] += 1
                continue
            tokens_saved = _entry_number(entry, "tokens_saved")
            input_tokens_original = _entry_number(entry, "input_tokens_original")
            input_tokens_optimized = _entry_number(entry, "input_tokens_optimized")
            has_complete_token_accounting = all(
                _entry_has_number(entry, attr)
                for attr in (
                    "input_tokens_original",
                    "input_tokens_optimized",
                    "tokens_saved",
                    "savings_percent",
                )
            )
            if tokens_saved > 0 and has_complete_token_accounting:
                compressed_requests.append(
                    {
                        "savings_pct": round(_entry_number(entry, "savings_percent"), 1),
                        "tokens_saved": tokens_saved,
                        "original": input_tokens_original,
                        "optimized": input_tokens_optimized,
                    }
                )
            elif not has_complete_token_accounting:
                uncompressed_reasons["unknown_token_accounting"] += 1
            elif input_tokens_original > 0:
                # Categorize why it wasn't compressed
                transforms = entry.transforms_applied or []
                if not transforms:
                    # Pipeline returned unchanged — likely all frozen
                    uncompressed_reasons["prefix_frozen"] += 1
                elif all("excluded" in t or "protected" in t for t in transforms):
                    uncompressed_reasons["no_compressible_content"] += 1
                elif input_tokens_original < 500:
                    uncompressed_reasons["too_small"] += 1
                else:
                    uncompressed_reasons["prefix_frozen"] += 1

    # Compute compression stats for requests that DID compress
    avg_compression = 0.0
    best_compression = 0.0
    best_detail = ""
    if compressed_requests:
        # Size-WEIGHTED, not a mean of per-request percentages. An unweighted
        # mean lets one tiny, highly-compressible request (e.g. a repeated log
        # line that folds 6,070 -> 83 tokens, 98.6%) dominate the headline while
        # the large real requests it is averaged with barely moved, so the card
        # can read "18.6% saved" on traffic whose forwarded bytes fell ~3%.
        # Weighting by original size makes the number mean what an operator
        # reads it as: the share of total tokens actually removed.
        _orig_total = sum(r["original"] for r in compressed_requests)
        _saved_total = sum(r["tokens_saved"] for r in compressed_requests)
        avg_compression = round(100.0 * _saved_total / _orig_total, 1) if _orig_total else 0.0
        best = max(compressed_requests, key=lambda r: r["savings_pct"])
        best_compression = best["savings_pct"]
        best_detail = f"{best['original']:,} → {best['optimized']:,} tokens"

    # Cost summary — what Headroom itself saved, priced into one card.
    #
    # The headline counts only layers Headroom causes: message compression,
    # tool-schema deferral and extension-attributed dollars. The provider's
    # prefix-cache discount is reported BESIDE it, never inside it: that
    # discount is paid on cache reads whether or not Headroom is in the path
    # (CacheAligner and prefix freeze improve the hit rate, they don't create
    # the discount), and it is an order of magnitude larger than compression on
    # a long agent session, so folding it in made a card that couldn't be
    # reconciled with the Tokens Saved counter next to it.
    #
    # Rows the attribution ledger flags ``realized=False`` (e.g. a model-routing
    # extension's decision-time delta) are summed under a ``projected`` key so
    # a reader can still split measured from estimated. Budget enforcement
    # keeps reading the unwidened ``savings_usd`` from the tracker.
    cost_stats = proxy.cost_tracker.stats() if proxy.cost_tracker else {}
    cost_input = cost_stats.get("cost_with_headroom_usd", 0.0)
    cost_output = cost_stats.get("output_cost_usd", 0.0)
    cost_with = cost_stats.get("total_cost_usd", cost_input)
    # Cache-aware valuation of the compressed-away tokens: what they would
    # actually have been billed at, given the cache mix of the requests they
    # were removed from. The list-priced figure feeds budgets and is kept in
    # the breakdown for comparison.
    compression_savings_list = cost_stats.get("savings_usd", 0.0)
    compression_savings = cost_stats.get("cache_aware_savings_usd", compression_savings_list)
    tool_savings = cost_stats.get("tool_savings_usd", 0.0)
    cache_net = prefix_cache_stats.get("totals", {}).get("net_savings_usd", 0.0)
    ext_realized_usd = 0.0
    ext_projected_usd = 0.0
    for row in getattr(metrics, "savings_by_source", {}).values():
        try:
            usd = float(row.get("usd", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        # tokens-only rows (tool_search) carry usd=0 here — the deferral is
        # priced from the tracker above, so nothing double-counts.
        if row.get("realized", True):
            ext_realized_usd += usd
        else:
            ext_projected_usd += usd
    measured_saved = compression_savings + tool_savings + ext_realized_usd
    total_saved_usd = round(measured_saved + ext_projected_usd, 2)
    # Baseline = what this session would have cost without Headroom, on the same
    # provider terms (cache discount included on both sides, since it applies
    # either way).
    cost_without = cost_with + measured_saved + ext_projected_usd
    # `> 0` is not a sufficient guard. ext_projected_usd is SIGNED -- routing
    # reports an upgrade as a negative saving -- so a session that routed up can
    # drive the baseline arbitrarily close to zero while real money was spent:
    # $1.59 spent + $0.63 measured - $2.21 projected left a $0.01 baseline, and
    # the card read "-39666.1%". A baseline that small is a cancellation
    # artifact, not a measurement, so report no percentage rather than one that
    # is wrong by three orders of magnitude.
    # The same holds when spend leaves out traffic the tracker could not price:
    # savings estimated for that traffic would be measured against a baseline
    # missing its spend, and an unpriced-only session would read 100%.
    _baseline_is_meaningful = cost_without > max(0.01, 0.05 * cost_with) and cost_stats.get(
        "spend_complete", True
    )
    savings_pct_cost = (
        round(total_saved_usd / cost_without * 100, 1) if _baseline_is_meaningful else 0.0
    )

    # Primary models used
    models = dict(metrics.requests_by_model)
    primary_model = max(models, key=lambda k: models[k]) if models else "unknown"
    api_requests = sum(v for k, v in models.items() if "count_tokens" not in k)

    # Build the summary
    summary: dict[str, Any] = {
        "mode": proxy.config.mode,
        "api_requests": api_requests,
        "primary_model": primary_model,
        "compression": {
            "requests_compressed": len(compressed_requests),
            "avg_compression_pct": avg_compression,
            "best_compression_pct": best_compression,
            "best_detail": best_detail,
            "total_tokens_removed": metrics.tokens_saved_total,
            "total_tokens_before": total_tokens_before,
            # Tool-schema deferral / turn-hook tool shrink, tracked apart from
            # message compression, so consumers can see the full picture.
            "tool_schema_tokens_saved": getattr(metrics, "tool_search_saved_total", 0),
            "total_tokens_saved_all_layers": (
                metrics.tokens_saved_total + getattr(metrics, "tool_search_saved_total", 0)
            ),
        },
        "uncompressed_requests": {k: v for k, v in uncompressed_reasons.items() if v > 0},
        "cost": {
            "without_headroom_usd": round(cost_without, 2),
            "with_headroom_usd": round(cost_with, 2),
            "with_headroom_input_usd": round(cost_input, 2),
            "with_headroom_output_usd": round(cost_output, 2),
            "total_saved_usd": total_saved_usd,
            "measured_saved_usd": round(measured_saved, 2),
            "projected_saved_usd": round(ext_projected_usd, 2),
            # 0.0 when no rate can be measured; ``savings_pct_available`` tells
            # that apart from a session that genuinely saved nothing.
            "savings_pct": savings_pct_cost,
            "savings_pct_available": _baseline_is_meaningful,
            # Provider-side, NOT part of total_saved_usd: the discount the
            # provider gives on cache reads, which Headroom helps land but does
            # not create. Already reflected in with_headroom_usd.
            "provider_cache_discount_usd": round(cache_net, 2),
            "breakdown": {
                "cache_savings_usd": round(cache_net, 2),
                "compression_savings_usd": round(compression_savings, 2),
                "compression_savings_list_usd": round(compression_savings_list, 2),
                "tool_search_savings_usd": round(tool_savings, 2),
                "tool_search_savings_basis": cost_stats.get("tool_savings_basis"),
                "extension_realized_usd": round(ext_realized_usd, 2),
                "extension_projected_usd": round(ext_projected_usd, 2),
            },
        },
    }

    # MCP-side compression: events written by `headroom mcp serve`
    # instances (one or more) to the shared stats log. Surfaces direct
    # tool invocations the proxy HTTP path never sees, plus the
    # `retrievals` counter — the load-bearing signal for over-compression
    # (if it grows linearly with turn count, our lossy compressors are
    # dropping info the model actually needs).
    summary["mcp"] = _aggregate_mcp_events()

    # Codex WS sessions compress per-unit on the long-lived /responses socket,
    # but turn-level records (which feed tokens_saved_total above) only land
    # when a response.completed frame carries usage. Surface the live per-unit
    # counters so a WS-only session doesn't read as "no activity" mid-turn.
    # Kept as a separate block rather than summed into the compression totals:
    # turns that DID record already contributed the same savings there, so
    # adding the unit sums on top would double-count.
    ws_units = getattr(metrics, "codex_ws_units_total", 0)
    if ws_units:
        summary["codex_ws"] = {
            "units_total": ws_units,
            "units_modified": getattr(metrics, "codex_ws_units_modified_total", 0),
            "tokens_saved": getattr(metrics, "codex_ws_unit_tokens_saved_sum", 0),
        }

    # Add tip if token mode would help
    if proxy.config.mode == PROXY_MODE_CACHE and uncompressed_reasons["prefix_frozen"] > 10:
        summary["tip"] = (
            "Most requests are prefix-frozen. Set HEADROOM_MODE=token "
            "to compress frozen messages and extend your session by ~25-35%."
        )

    return summary


class CostTracker:
    """Track costs and enforce budgets.

    Cost history is automatically pruned to prevent unbounded memory growth:
    - Entries older than 24 hours are removed
    - Maximum of 100,000 entries are kept

    Uses LiteLLM's community-maintained pricing database for accurate costs.
    See: https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json
    """

    MAX_COST_ENTRIES = 100_000
    # Used by _prune_old_costs(), called from record_tokens() on every request.
    # Must be >= the longest budget_period (monthly = up to 31 days), otherwise
    # get_period_cost() undercounts and check_budget() silently under-enforces.
    COST_RETENTION_HOURS = 744  # 31 days

    def __init__(
        self,
        budget_limit_usd: float | None = None,
        budget_period: str = "daily",
        estimated_basis_policy: str = DEFAULT_POLICY,
    ):
        self.budget_limit_usd = budget_limit_usd
        self.budget_period = budget_period
        # What estimated-basis spend does to enforcement. Normalized here so a
        # bad value degrades to the default instead of quietly disabling the
        # budget. See headroom.proxy.budget_basis_policy.
        self.estimated_basis_policy = resolve_estimated_basis_policy(estimated_basis_policy)

        # Cost tracking - using deque for efficient left-side removal
        self._costs: deque[CostEntry] = deque(maxlen=self.MAX_COST_ENTRIES)
        self._last_prune_time: datetime = datetime.now()
        # Current budget-window ledger and O(1) aggregates. ``_costs`` retains
        # the reporting history, while this deque evicts entries as soon as the
        # configured hourly/daily/monthly window advances. Each entry is added
        # and removed once, making expiry amortized O(1) instead of rescanning
        # up to MAX_COST_ENTRIES before every request (#3367). It is bounded by
        # the period, not by MAX_COST_ENTRIES: evicting an in-period entry would
        # drop spend that still counts against the budget (#4416).
        self._budget_costs: deque[CostEntry] = deque()
        self._budget_measured_usd = 0.0
        self._budget_estimated_usd = 0.0
        self._budget_estimated_records = 0
        # Price provenance is the second, independent ledger dimension (#3732):
        # spend booked at a guessed (unknown-model default) price. Tracked
        # apart from the usage-estimated bucket above so ``estimated_pct``
        # keeps its "input count was estimated" meaning.
        self._budget_price_estimated_usd = 0.0
        self._budget_price_estimated_records = 0
        # Union of the two for the enforcement policy: a record is
        # non-authoritative when EITHER its input count OR its price was
        # estimated. Tracked as its own aggregate (rather than summing the two
        # buckets) so a record estimated on both dimensions counts once.
        self._budget_non_authoritative_usd = 0.0
        # The ``block`` policy's predicate is this COUNT, not the float above:
        # repeated add/subtract of the same charges can leave a positive
        # floating-point residue (~1e-19) after every record has expired,
        # which kept the budget blocked on an empty ledger (#3825 re-review).
        self._budget_non_authoritative_records = 0
        # Authoritative spend maintained directly (the complement of
        # non-authoritative, updated on the same insert/evict paths) so the
        # ``ignore`` policy never derives it as total-minus-non-authoritative:
        # that subtraction rounds authoritative spend DOWN at the exact limit
        # and reopens an exhausted budget (#3825 re-review).
        self._budget_authoritative_usd = 0.0

        # Token savings per model (exact, no dollar estimation)
        self._tokens_saved_by_model: dict[str, int] = {}
        self._fixed_pricing_by_model: dict[str, tuple[float, float]] = {}
        self._input_spend_by_model: dict[str, float] = {}
        self._output_spend_by_model: dict[str, float] = {}
        # Compression savings dollars booked AT RECORD TIME, per request, at
        # that request's selected rates -- the same treatment spend capture
        # below and the folded path already use. Pricing accumulated saved
        # tokens at stats() read time repriced every earlier request
        # whenever a later request overwrote the model's stored fixed price
        # (#3825: two requests at $100/M then $10/M reported $2 of savings
        # instead of $11; reversed, $20). Two bases, mirroring the figures
        # stats() reports: flat list price, and cache-aware (the removed
        # tokens priced at the cache buckets they would have billed in, at
        # the savings context tier).
        self._savings_usd_by_model: dict[str, float] = {}
        self._cache_aware_savings_usd_by_model: dict[str, float] = {}
        # The long card's premium that tier-crossing requests' forwarded
        # tokens avoided, booked per request at that request's selected
        # rates for the same reason: a later override must not reprice (or
        # erase) an earlier request's premium.
        self._tier_crossing_premium_usd = 0.0
        # Tool-schema deferral per model, DISJOINT from _tokens_saved_by_model
        # (deferred schemas are never in the message counts). Tracked separately
        # so the compression-only figure stays available; `stats()` reports both
        # the split and the sum.
        self._tool_saved_by_model: dict[str, int] = {}
        # Dollar value of the deferred schemas, priced per request by
        # headroom.pricing.counterfactual.price_savings with the request's own
        # provider and cache mix: the figure the savings tracker and ledger
        # book for the same request. Its basis is the weakest seen.
        self._tool_savings_usd_by_model: dict[str, float] = {}
        self._tool_savings_basis: str | None = None
        self._tokens_sent_by_model: dict[str, int] = {}
        # Of _tokens_sent_by_model: the part that is the provider's own billed
        # count (the rest is Headroom's tokenizer estimate), and how many
        # requests it came from. The licence usage report sends both so the
        # cloud side can tell a billed figure from an estimate.
        self._provider_tokens_sent_by_model: dict[str, int] = {}
        self._provider_requests_by_model: dict[str, int] = {}
        # Completion tokens keyed by ``(model, long_context)`` — same reason as
        # the savings buckets: the >200k completion rate is a different number.
        self._output_tokens_by_tier: dict[tuple[str, bool], int] = {}
        self._requests_by_model: dict[str, int] = {}

        # API-reported cache breakdown per model (for accurate cost calculation)
        self._api_cache_read_by_model: dict[str, int] = {}
        self._api_cache_write_by_model: dict[str, int] = {}
        self._api_cache_write_5m_by_model: dict[str, int] = {}
        self._api_cache_write_1h_by_model: dict[str, int] = {}
        self._api_uncached_by_model: dict[str, int] = {}
        # Priced dollars of requests whose model label was folded into ``other``:
        # the read-time pass prices by label, and ``other`` has no price, so
        # those dollars are priced once here, at record time.
        self._folded_input_usd = 0.0
        self._folded_output_usd = 0.0
        self._folded_savings_usd = 0.0
        self._folded_cache_aware_savings_usd = 0.0
        # Set when a request's tool savings were priced but its spend could
        # not be: the spend total then misses traffic the savings include.
        self._savings_outran_spend = False

    def reset_runtime(self) -> None:
        """Reset in-memory cost/token counters for local test/debug use."""
        self._costs.clear()
        self._last_prune_time = datetime.now()
        self._budget_costs.clear()
        self._budget_measured_usd = 0.0
        self._budget_estimated_usd = 0.0
        self._budget_estimated_records = 0
        self._budget_price_estimated_usd = 0.0
        self._budget_price_estimated_records = 0
        self._budget_non_authoritative_usd = 0.0
        self._budget_non_authoritative_records = 0
        self._budget_authoritative_usd = 0.0
        self._tokens_saved_by_model.clear()
        self._fixed_pricing_by_model.clear()
        self._input_spend_by_model.clear()
        self._output_spend_by_model.clear()
        self._savings_usd_by_model.clear()
        self._cache_aware_savings_usd_by_model.clear()
        self._tier_crossing_premium_usd = 0.0
        self._tool_saved_by_model.clear()
        self._tool_savings_usd_by_model.clear()
        self._tool_savings_basis = None
        self._tokens_sent_by_model.clear()
        self._provider_tokens_sent_by_model.clear()
        self._provider_requests_by_model.clear()
        self._output_tokens_by_tier.clear()
        self._requests_by_model.clear()
        self._api_cache_read_by_model.clear()
        self._api_cache_write_by_model.clear()
        self._api_cache_write_5m_by_model.clear()
        self._api_cache_write_1h_by_model.clear()
        self._api_uncached_by_model.clear()
        self._folded_input_usd = 0.0
        self._folded_output_usd = 0.0
        self._folded_savings_usd = 0.0
        self._folded_cache_aware_savings_usd = 0.0
        self._savings_outran_spend = False

    def estimate_cost(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> float | None:
        """Estimate cost in USD using LiteLLM's pricing database.

        LiteLLM natively handles cache_read and cache_creation pricing
        for all providers (Anthropic, OpenAI, Google, etc.) in a single call.

        Args:
            model: Model name for pricing lookup
            input_tokens: Non-cached input tokens (excludes cache_read)
            output_tokens: Output tokens
            cache_read_tokens: Tokens served from cache (~10% of input rate)
            cache_write_tokens: Tokens written to cache (~125% of input rate)
        """
        if model.startswith("passthrough:"):
            return None

        litellm = _get_litellm_module()
        if litellm is None:
            _warn_pricing_once(
                "litellm_unavailable", "LiteLLM not available - cannot calculate costs", model
            )
            return None

        try:
            from headroom.pricing.litellm_pricing import resolve_litellm_model

            resolved_model = resolve_litellm_model(model)

            # litellm.cost_per_token handles all token types natively:
            # prompt_tokens at input rate, cache_read at ~10%, cache_creation at ~125%
            input_cost, output_cost = litellm.cost_per_token(
                model=resolved_model,
                prompt_tokens=input_tokens,
                completion_tokens=output_tokens,
                cache_read_input_tokens=cache_read_tokens,
                cache_creation_input_tokens=cache_write_tokens,
            )

            total_cost = input_cost + output_cost
            # A found-but-zero price is a price, not a missing one: a model
            # LiteLLM prices at $0 is genuinely free, and returning None
            # here would let the record path invent fallback charges for it
            # (#3825). Only a negative total -- which cost_per_token cannot
            # produce for a well-formed call -- still reads as unpriced.
            return float(total_cost) if total_cost >= 0 else None

        except Exception as e:
            _warn_pricing_once("estimate", "Failed to get pricing", model, e)
            return None

    def _prune_old_costs(self):
        """Remove cost entries older than retention period.

        Called periodically (every 5 minutes) to prevent unbounded memory growth.
        The deque maxlen provides a hard cap, but time-based pruning keeps
        memory usage proportional to actual traffic patterns.
        """
        now = datetime.now()
        # Only prune every 5 minutes to avoid overhead
        if (now - self._last_prune_time).total_seconds() < 300:
            return

        self._last_prune_time = now
        cutoff = now - timedelta(hours=self.COST_RETENTION_HOURS)

        # Remove entries from the left (oldest) while they're older than cutoff
        while self._costs and self._costs[0].timestamp < cutoff:
            self._costs.popleft()

    def record_tokens(
        self,
        model: str,
        tokens_saved: int,
        tokens_sent: int,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        cache_write_5m_tokens: int = 0,
        cache_write_1h_tokens: int = 0,
        uncached_tokens: int = 0,
        output_tokens: int = 0,
        cache_inferred: bool = False,
        tool_schema_saved: int = 0,
        provider_reported: bool = False,
        price_basis: str = PRICE_BASIS_MEASURED,
        pricing: tuple[float, float] | None = None,
        pricing_override: bool = False,
        provider: str | None = None,
        replayed_saved: int = 0,
        local_tokens: int = 0,
    ) -> tuple[float | None, float | None, float | None]:
        """Record token counts per model and accumulate request cost for budget enforcement.

        Args:
            model: Model name.
            tokens_saved: Tokens removed by compression (Headroom's count).
            tokens_sent: Input tokens sent: the provider's billed count when
                ``provider_reported``, else Headroom's local estimate.
            cache_read_tokens: Cache read tokens from API response usage.
            cache_write_tokens: Cache write tokens from API response usage.
            uncached_tokens: Non-cached input tokens from API response usage.
            output_tokens: Output tokens from API response usage.
            cache_inferred: True when ``cache_write_tokens`` was DERIVED from the
                uncached portion rather than reported by the provider (OpenAI
                exposes no write counter). Such a value is the same tokens as
                ``uncached_tokens``, so it is excluded from the billed prompt
                total and from the write premium. Defaults False, which preserves
                behaviour for providers that report disjoint buckets.
            tool_schema_saved: Tokens withheld by tool-schema deferral for this
                request. Disjoint from ``tokens_saved`` — deferred schemas never
                enter the message token counts, so they moved neither
                ``tokens_saved`` nor ``tokens_sent`` and had nowhere to be
                attributed. The dashboard's per-model "Tokens Saved" column
                therefore showed compression only, while the headline above it
                counted both.
            provider_reported: True when ``tokens_sent`` is the provider's own
                billed input (uncached + cache read + cache write).
            price_basis: Provenance of the price the cost was computed at
                (:data:`~headroom.proxy.budget_basis_policy.PRICE_BASIS_MEASURED`
                or ``PRICE_BASIS_ESTIMATED``). Independent of the usage basis:
                a record may carry provider-reported usage priced at the
                unknown-model default guess (#3732). An unrecognized value
                degrades to measured rather than silently changing enforcement.
            pricing: Provider-resolved per-1M (input, output) USD for this
                model, from the provider's own per-lookup resolution (explicit
                config -> LiteLLM -> built-in table -> unknown default,
                #3732). Used when ``estimate_cost`` (LiteLLM) can't price
                the model, so the request books a labelled fallback entry
                instead of silently recording $0. When None, the generic
                unknown-model default ($3.00/$10 per 1M) stands in and the
                entry is stamped PRICE_BASIS_ESTIMATED.
            pricing_override: Treat supplied rates as the operator-selected fixed price,
                ahead of LiteLLM. Uses the provider's 50% cache-read convention;
                catalog pricing otherwise retains native cache/context tiers.
                The selected price also values this request's tool-schema
                savings, so spend and savings share one price basis.
            provider: The request's wire provider. It places a model the name
                does not identify in its cache-pricing family, as for the
                savings tracker.
            replayed_saved: The share of ``tokens_saved`` an earlier turn of
                this conversation already removed. It prices as cached-prefix
                content instead of live zone, and only when the request
                reported a cache breakdown.
            local_tokens: Headroom's own count of the forwarded prompt, passed
                apart from ``tokens_sent`` because that is the billed count
                when ``provider_reported``. It takes part in choosing the
                long-context tier the savings are valued at, exactly as the
                savings tracker uses it, and never in what was spent.

        Returns:
            ``(input_usd, cache_read_usd, output_usd)`` — the dollars this
            request just booked at its selected price, so the outcome funnel
            can carry the same figures into the savings history instead of
            letting history reprice the request from its own estimator
            (#3825: an operator-priced fully-cached request booked $0.50 in
            the ledger while daily history reported the $1.50 fallback).
            A component is None when no selected price booked it (e.g.
            passthrough traffic); callers fall back to their estimator for
            that component only.
        """
        # Post-guard invariant (all providers): Headroom never forwards a request
        # larger than the original (handlers revert any inflation before sending),
        # so compression savings are >= 0 by construction. A negative here is an
        # intermediate/hook token-count artifact that never reached the model;
        # clamp it so `total_tokens_removed` reflects actually-forwarded bytes
        # instead of surfacing spurious negatives (verified clean on the wire).
        if tokens_saved < 0:
            logger.debug(
                "record_tokens: clamping negative tokens_saved=%d to 0 for %s (artifact; wire not inflated)",
                tokens_saved,
                model,
            )
            tokens_saved = 0
        key = bounded_model_key(model, self._requests_by_model)
        self._tokens_saved_by_model[key] = self._tokens_saved_by_model.get(key, 0) + tokens_saved
        self._tool_saved_by_model[key] = self._tool_saved_by_model.get(key, 0) + max(
            0, tool_schema_saved
        )
        # A request the provider reported no cache data for (or whose write
        # counter was inferred, not billed) falls back to list price for its
        # full share.
        write_eff = 0 if cache_inferred else max(0, cache_write_tokens)
        # The TTL split must follow the same rule as the total it belongs to:
        # an inferred write is the same tokens as `uncached_tokens` and was
        # never billed as a write at any TTL, so its 5m/1h breakdown is not a
        # breakdown of anything. Zeroing them keeps the mix internally
        # consistent -- otherwise a provider-less write total of 0 would arrive
        # alongside nonzero TTL buckets and be re-derived right back.
        write_5m_eff = 0 if cache_inferred else max(0, cache_write_5m_tokens)
        write_1h_eff = 0 if cache_inferred else max(0, cache_write_1h_tokens)
        billed_prompt = max(0, cache_read_tokens) + write_eff + max(0, uncached_tokens)
        threshold = _long_context_threshold(model)
        # Spend is billed by the provider's tier, set by its own count.
        billed_forwarded = max(billed_prompt, tokens_sent)
        long_context = billed_forwarded > threshold
        # Removed tokens are valued at the larger of that and Headroom's local
        # count, as the savings tracker does, so the session summary and
        # telemetry price them at the same tier.
        savings_long_context = max(billed_forwarded, local_tokens) > threshold
        # Compression that kept the BILLED prompt under the threshold: the
        # removed tokens would have billed at the long card, and so would
        # everything forwarded. Decided on the billed count, because the
        # provider's tier is what the premium is avoided against; a local
        # count over the cutoff must not rule it out. The forwarded tokens
        # are captured here and priced into the avoided premium once this
        # request's selected rates are known (see the savings booking below).
        crossed = not long_context and billed_forwarded + tokens_saved > threshold
        crossing_tokens = [0.0] * 5
        if crossed:
            w1h = min(write_1h_eff, write_eff)
            if billed_prompt > 0:
                crossing_tokens[0] += max(0, cache_read_tokens)
                crossing_tokens[1] += write_eff - w1h
                crossing_tokens[2] += w1h
                crossing_tokens[3] += max(0, uncached_tokens)
            else:
                crossing_tokens[3] += max(0, tokens_sent)
            crossing_tokens[4] += max(0, output_tokens)
        replayed_saved = min(max(0, replayed_saved), max(0, tokens_saved))
        fresh_saved = tokens_saved - replayed_saved
        # Cache-bucket shares of this request's removed tokens, priced into
        # dollars below once the selected rates are resolved. Write shares
        # are kept APART BY TTL: a 1h write bills at 2.00x the base input
        # rate against a 5m write's 1.25x, so one combined bucket would
        # charge every 1h write the 5m rate.
        fresh_w5m = fresh_w1h = fresh_list = 0.0
        if fresh_saved > 0:
            # Message compression works the LIVE ZONE only: handlers freeze the
            # cached prefix (system + prior turns) byte-for-byte for prefix-cache
            # safety and compress the newly appended delta. The removed tokens
            # therefore could never have been billed as cache reads — the read
            # bucket is the frozen prefix, which Headroom did not touch. Pricing
            # them by the WHOLE request's mix valued a warm turn's savings at
            # ~0.1x, an order of magnitude under what the provider would have
            # charged for that same content in the live zone. Split over the
            # live-zone mix (write + uncached) instead; tool-schema deferral
            # below keeps the full-request mix, because deferred schemas do sit
            # in the cached prefix.
            _read, fresh_w5m, fresh_w1h, fresh_list = _bucket_by_cache_mix(
                fresh_saved,
                cache_read_tokens=0,
                cache_write_tokens=write_eff,
                cache_write_5m_tokens=write_5m_eff,
                cache_write_1h_tokens=write_1h_eff,
                uncached_tokens=uncached_tokens,
                region="live_zone",
            )
        replayed_read = replayed_w5m = replayed_w1h = replayed_list = 0.0
        if replayed_saved > 0 and billed_prompt > 0:
            replayed_read, replayed_w5m, replayed_w1h, replayed_list = _bucket_by_cache_mix(
                replayed_saved,
                cache_read_tokens=cache_read_tokens,
                cache_write_tokens=write_eff,
                cache_write_5m_tokens=write_5m_eff,
                cache_write_1h_tokens=write_1h_eff,
                uncached_tokens=uncached_tokens,
                region="history",
            )
        # Tool-schema savings are priced below, once this request's
        # selected price is resolved: pricing them here valued an
        # override-priced request's removed schemas at catalog rates
        # while its spend booked at the override (#3825 re-review).
        self._tokens_sent_by_model[key] = self._tokens_sent_by_model.get(key, 0) + tokens_sent
        if provider_reported:
            self._provider_tokens_sent_by_model[key] = (
                self._provider_tokens_sent_by_model.get(key, 0) + tokens_sent
            )
            self._provider_requests_by_model[key] = self._provider_requests_by_model.get(key, 0) + 1
        okey = (key, long_context)
        self._output_tokens_by_tier[okey] = self._output_tokens_by_tier.get(okey, 0) + max(
            0, output_tokens
        )
        self._requests_by_model[key] = self._requests_by_model.get(key, 0) + 1
        self._api_cache_read_by_model[key] = (
            self._api_cache_read_by_model.get(key, 0) + cache_read_tokens
        )
        self._api_cache_write_by_model[key] = self._api_cache_write_by_model.get(key, 0) + write_eff
        self._api_cache_write_5m_by_model[key] = (
            self._api_cache_write_5m_by_model.get(key, 0) + write_5m_eff
        )
        self._api_cache_write_1h_by_model[key] = (
            self._api_cache_write_1h_by_model.get(key, 0) + write_1h_eff
        )
        self._api_uncached_by_model[key] = self._api_uncached_by_model.get(key, 0) + uncached_tokens
        # Resolve the selected price BEFORE folded accounting, so the ledger
        # entry and a folded ``other`` label book the same dollars once.
        # Previously the folded path ran first and re-resolved the catalog,
        # so an override-priced request booked $20.20 in the ledger but
        # $0.51 on the card, and an unknown model's cache reads booked $1.50
        # in the ledger but $0.00 in totals() (#3825). The single folded
        # call therefore lives below, after the selected price is resolved,
        # and carries main's fresh/replayed split with it.
        #
        # Populate _costs so check_budget() has real data to enforce against.
        # When the call site had no API usage breakdown (all cache/uncached
        # fields are 0), fall back to tokens_sent so input cost isn't
        # silently dropped from the budget.
        #
        # That fallback is a guess, and check_budget() is a hard control, so the
        # record is stamped ``estimated`` and warned about once per model (#2713).
        # The fallback behaviour itself is unchanged — the estimate is now
        # labelled rather than indistinguishable from provider-reported usage.
        # ``litellm.cost_per_token`` wants the TOTAL prompt in ``prompt_tokens``:
        # measured, it charges
        #     (prompt - cache_read - cache_creation) * input_rate
        #   + cache_read * read_rate
        #   + cache_creation * write_rate
        # Passing only the uncached slice therefore drives the input term
        # NEGATIVE once anything was cached, and ``estimate_cost`` returns None on
        # a non-positive total — so no CostEntry was appended and ``check_budget()``
        # saw $0. Every cache-warm request, i.e. the normal case in an agent
        # session, was booking zero spend and the budget could never trip.
        # Measured before this fix, 100k prompt with 80k cached:
        #   gpt-5 $-0.065, gpt-4o-mini $-0.003, claude-sonnet-4-5 $-0.156.
        #
        # An INFERRED cache-write (OpenAI exposes no write counter, so the
        # uncached portion is used as a write proxy) is the SAME tokens as
        # ``uncached_tokens``. Adding it to the total would double-count the
        # prompt, and charging it at the write premium would invent a cost OpenAI
        # does not have — so it is excluded from both.
        effective_cache_write = write_eff
        basis = COST_BASIS_MEASURED
        input_tokens = uncached_tokens + cache_read_tokens + effective_cache_write
        if not (uncached_tokens or cache_read_tokens or cache_write_tokens):
            input_tokens = tokens_sent
            basis = COST_BASIS_ESTIMATED
            _warn_estimated_basis_once(key)
        cost: float | None
        fixed_pricing: tuple[float, float] | None = None
        catalog_prices: tuple[float, float, float, float] | None = None
        if pricing_override and pricing is not None:
            # Operator-selected fixed rates beat a successful catalog lookup.
            # Use the provider's existing 50% cache-read convention for overrides;
            # ordinary catalog pricing retains native cache and context tiers.
            cost = _fallback_cost_usd(
                input_tokens, output_tokens, cache_read_tokens, effective_cache_write, pricing
            )
            fixed_pricing = pricing
        else:
            cost = self.estimate_cost(
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_read_tokens=cache_read_tokens,
                cache_write_tokens=effective_cache_write,
            )
        entry_price_basis = price_basis
        if cost is None and not model.startswith("passthrough:"):
            # LiteLLM can't price this model (unknown to the catalog, or
            # LiteLLM absent). Book the provider's per-lookup fallback price
            # instead of recording nothing: an unpriced model previously
            # contributed $0 to the ledger and the budget could never trip on
            # it (#3825 review). ``passthrough:`` models genuinely have no
            # price and keep the old no-entry behaviour.
            #
            # The fallback fires only for a model no price source knows.
            # When the caller supplied no pricing but the catalog DOES price
            # the model (``_get_cache_prices`` resolves it even though
            # ``litellm.cost_per_token`` could not -- a valid $0 row, or a
            # cache-only catalog entry), booking the fallback would invent
            # charges for valid pricing (#3825): a free catalog model keeps
            # booking $0, and a cache-sliced model keeps its catalog rates.
            catalog_prices = (
                None
                if pricing is not None
                else self._get_cache_prices(model, long_context=long_context, include_fixed=False)
            )
            if catalog_prices is None:
                fallback = pricing if pricing is not None else _UNKNOWN_MODEL_DEFAULT_PRICING_PER_1M
                fixed_pricing = fallback
                if pricing is None:
                    # Generic path: LiteLLM already failed, so this is the
                    # unknown-model default guess, not a lookup.
                    entry_price_basis = PRICE_BASIS_ESTIMATED
                computed = _fallback_cost_usd(
                    input_tokens,
                    output_tokens,
                    cache_read_tokens,
                    effective_cache_write,
                    fallback,
                )
                cost = computed if computed > 0 else None
        if cost is not None:
            entry = CostEntry(
                datetime.now(),
                cost,
                basis,
                entry_price_basis
                if entry_price_basis == PRICE_BASIS_ESTIMATED
                else PRICE_BASIS_MEASURED,
            )
            self._costs.append(entry)
            self._record_budget_cost(entry)
            self._prune_old_costs()

        if tool_schema_saved > 0:
            # Deferred schemas sit in the cached PREFIX, ahead of every cache
            # breakpoint, so on a warm turn they are entirely a cache read.
            # Priced per request by the same call and inputs (provider,
            # cache mix, fallback rate, billed tier) the savings tracker and
            # the ledger use, so the session summary cannot disagree with
            # either — and, when this request selected a fixed price, at
            # that price's bucket rates (the same 50% cache-read
            # convention spend just used), so the summary never adds
            # catalog-priced savings to override-priced spend (#3825
            # re-review). Catalog-priced requests keep the catalog
            # counterfactual.
            from headroom.pricing.counterfactual import (
                CacheMix,
                fixed_price_rates,
                price_deferred_tool_savings,
                weakest_basis,
            )
            from headroom.proxy.savings_tracker import DEFAULT_FALLBACK_INPUT_COST_PER_TOKEN

            # A guessed price (unknown-model default, stamped estimated)
            # is not a selection: its savings keep the labelled fallback
            # counterfactual the savings tracker and ledger share, rather
            # than pricing at the guess as if it were exact.
            selected_fixed = (
                fixed_pricing
                if fixed_pricing is not None and entry_price_basis != PRICE_BASIS_ESTIMATED
                else None
            )
            priced = price_deferred_tool_savings(
                tool_schema_saved,
                model=model,
                mix=CacheMix.from_usage(
                    cache_read_tokens=cache_read_tokens,
                    cache_write_tokens=cache_write_tokens,
                    cache_write_5m_tokens=cache_write_5m_tokens,
                    cache_write_1h_tokens=cache_write_1h_tokens,
                    uncached_input_tokens=uncached_tokens,
                    cache_inferred=cache_inferred,
                ),
                provider=provider,
                fallback_rate_per_token=DEFAULT_FALLBACK_INPUT_COST_PER_TOKEN,
                fixed_rates=(
                    fixed_price_rates(selected_fixed[0]) if selected_fixed is not None else None
                ),
            )
            self._tool_savings_usd_by_model[key] = (
                self._tool_savings_usd_by_model.get(key, 0.0) + priced.usd
            )
            self._tool_savings_basis = weakest_basis(self._tool_savings_basis, priced.basis)

        # Spend completeness for the savings rate is decided from THIS
        # request's selected pricing provenance (#3825): operator-fixed and
        # catalog pricing (including a free or cache-only catalog row, where
        # ``cost`` stays None) are authoritative, while the unknown-model
        # guess and genuinely unpriced traffic are not. Estimated spend
        # joining a session that has priced tool savings keeps the rate
        # unavailable, in either request order -- a guessed price stored
        # for an earlier request is not catalog coverage for this one.
        spend_is_estimated = entry_price_basis == PRICE_BASIS_ESTIMATED or (
            cost is None and catalog_prices is None
        )
        if spend_is_estimated and self._tool_savings_usd_by_model.get(key, 0.0) > 0:
            self._savings_outran_spend = True

        booked_usd: tuple[float | None, float | None, float | None] = (None, None, None)
        if key == OTHER_MODEL and model != OTHER_MODEL:
            booked_usd = self._book_folded_usd(
                model,
                long_context=long_context,
                savings_long_context=savings_long_context or crossed,
                tokens_saved=fresh_saved,
                replayed_saved=replayed_saved,
                tokens_sent=tokens_sent,
                cache_read=cache_read_tokens,
                write=write_eff,
                write_5m=write_5m_eff,
                write_1h=write_1h_eff,
                uncached=uncached_tokens,
                output=output_tokens,
                selected_pricing=fixed_pricing,
            )

        # The selected price and ledger entry are resolved above, before
        # folded accounting, so a folded label books the same dollars the
        # ledger just booked instead of re-resolving the catalog (#3825).

        # Capture spend at request time so catalog/override changes cannot
        # reprice historical traffic. Keyed by the BOUNDED label (``key``),
        # never the raw client-supplied name, so these maps stay within the
        # same 201-entry cap as every other per-model map (#3825: 250
        # supplied names created 250 entries). A request whose label folded
        # into ``other`` is skipped here: its dollars are priced once by
        # ``_book_folded_usd`` above, and capturing them again would
        # double-count them. A request literally NAMED ``other`` is not
        # folded -- it is a selected request, and its spend is captured here
        # (#3825 re-review): the folded path above never ran for it, so
        # skipping it left its dollars in the ledger but $0.00 in totals().
        # Its price is resolved from the already-selected ``fixed_pricing``
        # directly and is NOT stored in ``_fixed_pricing_by_model``: that map
        # is consulted for folded models too, and an ``other`` entry there
        # would misprice folded traffic -- and double-count folded savings
        # in stats() -- at this request's rate.
        if (key != OTHER_MODEL and key != OTHER_PASSTHROUGH_MODEL) or model == OTHER_MODEL:
            if key != OTHER_MODEL:
                if fixed_pricing is not None:
                    self._fixed_pricing_by_model[key] = fixed_pricing
                else:
                    self._fixed_pricing_by_model.pop(key, None)
            if model == OTHER_MODEL and fixed_pricing is not None:
                input_price = fixed_pricing[0] / 1_000_000
                rates: tuple[float, float, float, float] | None = (
                    0.5 * input_price,
                    input_price,
                    input_price,
                    input_price,
                )
            else:
                rates = self._get_cache_prices(model, long_context=long_context)
            booked_input_usd: float | None = None
            booked_read_usd: float | None = None
            booked_output_usd: float | None = None
            if rates is not None:
                read_price, write_5m_price, write_1h_price, input_price = rates
                if cache_read_tokens or write_eff or uncached_tokens:
                    billed_write_1h = min(write_1h_eff, write_eff)
                    billed_write_5m = write_eff - billed_write_1h
                    booked_read_usd = max(0, cache_read_tokens) * read_price
                    input_spend = (
                        booked_read_usd
                        + billed_write_5m * write_5m_price
                        + billed_write_1h * write_1h_price
                        + max(0, uncached_tokens) * input_price
                    )
                else:
                    booked_read_usd = 0.0
                    input_spend = max(0, tokens_sent) * input_price
                booked_input_usd = input_spend
                self._input_spend_by_model[key] = (
                    self._input_spend_by_model.get(key, 0.0) + input_spend
                )
            if model == OTHER_MODEL and fixed_pricing is not None:
                output_price: float | None = fixed_pricing[1] / 1_000_000
            else:
                output_price = self._get_output_price(model, long_context=long_context)
            if output_price is not None:
                booked_output_usd = max(0, output_tokens) * output_price
                self._output_spend_by_model[key] = (
                    self._output_spend_by_model.get(key, 0.0) + booked_output_usd
                )

            # Book this request's compression savings dollars NOW, at its
            # selected rates -- the mirror of the spend capture above and of
            # ``_book_folded_usd`` for folded labels. stats() used to price
            # the accumulated saved tokens at read time through
            # ``_get_cache_prices``, which consults ``_fixed_pricing_by_model``
            # -- the map each request overwrites -- so a later request's rate
            # repriced every earlier request's savings (#3825: rates 100 then
            # 10 reported $2 of savings instead of $11; reversed, $20). The
            # literal name ``other`` books here too, at its selected rate,
            # without that rate entering the shared overflow label's map
            # entry: it previously resolved no stored rate at read time and
            # reported $0 of savings on $10 of spend. ``passthrough:`` models
            # stay unbooked, matching stats()'s exclusion of them.
            if not model.startswith("passthrough:"):
                flat_prices: tuple[float, float, float, float] | None
                cache_aware_prices: tuple[float, float, float, float] | None
                if fixed_pricing is not None:
                    selected_input_price = fixed_pricing[0] / 1_000_000
                    flat_prices = (
                        0.5 * selected_input_price,
                        selected_input_price,
                        selected_input_price,
                        selected_input_price,
                    )
                    cache_aware_prices = flat_prices
                else:
                    flat_prices = self._get_cache_prices(model)
                    cache_aware_prices = self._get_cache_prices(
                        model,
                        long_context=savings_long_context or crossed,
                        for_billing=False,
                    )
                if flat_prices is not None:
                    self._savings_usd_by_model[key] = (
                        self._savings_usd_by_model.get(key, 0.0)
                        + (fresh_saved + replayed_saved) * flat_prices[3]
                    )
                if cache_aware_prices is not None:
                    self._cache_aware_savings_usd_by_model[key] = (
                        self._cache_aware_savings_usd_by_model.get(key, 0.0)
                        + fresh_w5m * cache_aware_prices[1]
                        + fresh_w1h * cache_aware_prices[2]
                        + fresh_list * cache_aware_prices[3]
                        + replayed_read * cache_aware_prices[0]
                        + replayed_w5m * cache_aware_prices[1]
                        + replayed_w1h * cache_aware_prices[2]
                        + replayed_list * cache_aware_prices[3]
                    )
                if crossed and fixed_pricing is None:
                    # The long card's premium the forwarded tokens avoided.
                    # A fixed selected price has no long tier (the convention
                    # rates are tier-invariant), so its premium is zero by
                    # construction; catalog premiums book at this request's
                    # catalog rates so a later override cannot erase them.
                    long_prices = self._get_cache_prices(model, long_context=True)
                    base_prices = self._get_cache_prices(model)
                    if long_prices is not None and base_prices is not None:
                        premium = sum(
                            tokens * max(0.0, hi - lo)
                            for tokens, hi, lo in zip(
                                crossing_tokens[:4], long_prices, base_prices, strict=True
                            )
                        )
                        long_out = self._get_output_price(model, long_context=True)
                        base_out = self._get_output_price(model)
                        if long_out is not None and base_out is not None:
                            premium += crossing_tokens[4] * max(0.0, long_out - base_out)
                        self._tier_crossing_premium_usd += premium
            booked_usd = (booked_input_usd, booked_read_usd, booked_output_usd)
        return booked_usd

    def _period_cutoff(self, now: datetime | None = None) -> datetime:
        """Start of the current budget period."""
        now = now or datetime.now()

        if self.budget_period == "hourly":
            return now - timedelta(hours=1)
        if self.budget_period == "daily":
            return now.replace(hour=0, minute=0, second=0, microsecond=0)
        # monthly
        return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)

    def _subtract_budget_cost(self, entry: CostEntry) -> None:
        if entry.basis == COST_BASIS_ESTIMATED:
            self._budget_estimated_usd -= entry.cost_usd
            self._budget_estimated_records -= 1
        else:
            self._budget_measured_usd -= entry.cost_usd
        if entry.price_basis == PRICE_BASIS_ESTIMATED:
            self._budget_price_estimated_usd -= entry.cost_usd
            self._budget_price_estimated_records -= 1
        if self._is_non_authoritative(entry):
            self._budget_non_authoritative_usd -= entry.cost_usd
            if entry.cost_usd > 0:
                self._budget_non_authoritative_records -= 1
        else:
            self._budget_authoritative_usd -= entry.cost_usd

    @staticmethod
    def _is_non_authoritative(entry: CostEntry) -> bool:
        """True when the record is a guess on either provenance dimension.

        Usage-estimated (no provider breakdown) OR price-estimated
        (unknown-model default price, #3732): both make a budget decision
        against the record non-authoritative under the estimated-basis policy.
        """
        return entry.basis == COST_BASIS_ESTIMATED or entry.price_basis == PRICE_BASIS_ESTIMATED

    def _refresh_budget_window(self, now: datetime | None = None) -> None:
        """Evict expired current-period entries, each exactly once."""
        cutoff = self._period_cutoff(now)
        while self._budget_costs and self._budget_costs[0].timestamp < cutoff:
            self._subtract_budget_cost(self._budget_costs.popleft())

        if not self._budget_costs:
            # The window is empty, so every aggregate is zero BY CONSTRUCTION.
            # Zero them outright instead of only clamping negative residue:
            # repeated add/subtract of the same charges can also leave a tiny
            # POSITIVE residue (~1e-19), which the ``block`` policy read as
            # live guessed spend and kept refusing traffic on an empty ledger
            # (#3825 re-review).
            self._budget_measured_usd = 0.0
            self._budget_estimated_usd = 0.0
            self._budget_estimated_records = 0
            self._budget_price_estimated_usd = 0.0
            self._budget_price_estimated_records = 0
            self._budget_non_authoritative_usd = 0.0
            self._budget_non_authoritative_records = 0
            self._budget_authoritative_usd = 0.0
            return

        # Repeated floating-point additions/subtractions can leave a tiny
        # negative residue after a complete window rollover.
        self._budget_measured_usd = max(0.0, self._budget_measured_usd)
        self._budget_estimated_usd = max(0.0, self._budget_estimated_usd)
        self._budget_estimated_records = max(0, self._budget_estimated_records)
        self._budget_price_estimated_usd = max(0.0, self._budget_price_estimated_usd)
        self._budget_price_estimated_records = max(0, self._budget_price_estimated_records)
        self._budget_non_authoritative_usd = max(0.0, self._budget_non_authoritative_usd)
        self._budget_non_authoritative_records = max(0, self._budget_non_authoritative_records)
        self._budget_authoritative_usd = max(0.0, self._budget_authoritative_usd)

    def _record_budget_cost(self, entry: CostEntry) -> None:
        """Add one entry to the current-period aggregate in amortized O(1)."""
        self._refresh_budget_window(entry.timestamp)
        self._budget_costs.append(entry)
        if entry.basis == COST_BASIS_ESTIMATED:
            self._budget_estimated_usd += entry.cost_usd
            self._budget_estimated_records += 1
        else:
            self._budget_measured_usd += entry.cost_usd
        if entry.price_basis == PRICE_BASIS_ESTIMATED:
            self._budget_price_estimated_usd += entry.cost_usd
            self._budget_price_estimated_records += 1
        if self._is_non_authoritative(entry):
            self._budget_non_authoritative_usd += entry.cost_usd
            if entry.cost_usd > 0:
                self._budget_non_authoritative_records += 1
        else:
            self._budget_authoritative_usd += entry.cost_usd

    def get_period_cost(self, basis: str | None = None) -> float:
        """Get cost for current budget period.

        With no argument this is the total spend booked in the period,
        regardless of how each record's input count was derived. Pass a basis
        (``"measured"`` / ``"estimated"``) to get just that slice.
        """
        breakdown = self.period_cost_breakdown()
        if basis == COST_BASIS_MEASURED:
            return float(breakdown["measured_usd"])
        if basis == COST_BASIS_ESTIMATED:
            return float(breakdown["estimated_usd"])
        if basis is not None:
            return 0.0
        return float(breakdown["total_usd"])

    def period_cost_breakdown(self) -> dict[str, Any]:
        """Split the period's booked spend by how its input count was derived.

        ``estimated_usd`` is spend whose input token count came from Headroom's
        own estimate because the provider returned no usage breakdown. Keeping
        it separable is the point: a budget refusal driven by a guess should be
        distinguishable from one driven by provider-reported usage (#2713).

        ``price_estimated_usd`` is the independent second dimension (#3732):
        spend computed at a guessed (unknown-model default) price. It is
        reported apart so ``estimated_pct`` keeps its "input count was
        estimated" meaning; ``non_authoritative_usd`` is the union the
        enforcement policy acts on.
        """
        self._refresh_budget_window()
        measured_usd = self._budget_measured_usd
        estimated_usd = self._budget_estimated_usd
        records = len(self._budget_costs)
        estimated_records = self._budget_estimated_records
        price_estimated_usd = self._budget_price_estimated_usd
        price_estimated_records = self._budget_price_estimated_records
        non_authoritative_usd = self._budget_non_authoritative_usd
        non_authoritative_records = self._budget_non_authoritative_records
        authoritative_usd = self._budget_authoritative_usd

        total_usd = measured_usd + estimated_usd
        return {
            "period": self.budget_period,
            "policy": self.estimated_basis_policy,
            "total_usd": total_usd,
            "measured_usd": measured_usd,
            "estimated_usd": estimated_usd,
            "estimated_pct": round(estimated_usd / total_usd * 100, 1) if total_usd > 0 else 0.0,
            "records": records,
            "estimated_records": estimated_records,
            "price_estimated_usd": price_estimated_usd,
            "price_estimated_records": price_estimated_records,
            "non_authoritative_usd": non_authoritative_usd,
            "non_authoritative_records": non_authoritative_records,
            "authoritative_usd": authoritative_usd,
        }

    def check_budget(self) -> tuple[bool, float]:
        """Check if within budget. Returns (allowed, remaining).

        How non-authoritative spend participates is governed by
        ``estimated_basis_policy``: ``count`` (default) enforces against total
        spend exactly as before, ``ignore`` enforces against authoritative
        spend only, and ``block`` refuses outright once the period holds any
        non-authoritative spend rather than enforcing a hard limit against a
        guess.

        A record is non-authoritative when EITHER its input count was estimated
        (no provider usage breakdown, #2713) OR its price came from estimated
        pricing rather than a configured or catalog rate (#3732) — the two
        provenance dimensions stay separable in reporting, but the policy
        treats both as guesses.
        """
        if self.budget_limit_usd is None:
            return True, float("inf")

        breakdown = self.period_cost_breakdown()

        if (
            self.estimated_basis_policy == BUDGET_BASIS_BLOCK
            and breakdown["non_authoritative_records"] > 0
        ):
            return False, 0.0

        if self.estimated_basis_policy == BUDGET_BASIS_IGNORE:
            # Authoritative spend is maintained directly, never derived as
            # total-minus-non-authoritative: the subtraction can round the
            # authoritative figure down at the exact limit and admit another
            # paid request against an exhausted budget (#3825 re-review).
            period_cost = breakdown["authoritative_usd"]
        else:
            period_cost = breakdown["total_usd"]

        remaining = self.budget_limit_usd - period_cost
        return remaining > 0, max(0, remaining)

    def budget_denial_detail(self) -> str:
        """Human-readable reason a request was refused on budget grounds.

        Built here rather than in the handler so the message can name what the
        ledger actually knows — specifically how much of the period's spend was
        booked from Headroom's own token estimate, and how much was priced
        using estimated pricing. The price-estimated aggregate covers every
        guessed rate (a family-prefix estimate as well as the unknown-model
        default), so the message describes it as estimated pricing rather
        than naming one specific fallback the charge may not have used.
        """
        breakdown = self.period_cost_breakdown()
        estimated_usd = breakdown["estimated_usd"]
        price_estimated_usd = breakdown["price_estimated_usd"]

        if (
            self.estimated_basis_policy == BUDGET_BASIS_BLOCK
            and breakdown["non_authoritative_records"] > 0
        ):
            reasons = []
            if estimated_usd > 0:
                reasons.append(
                    f"${estimated_usd:.4f} was booked from Headroom's own token "
                    "estimate because the provider returned no usage breakdown"
                )
            if price_estimated_usd > 0:
                reasons.append(
                    f"${price_estimated_usd:.4f} was priced using estimated pricing "
                    "because no configured or catalog price exists for the model"
                )
            return (
                f"Budget enforcement blocked for {self.budget_period} period: "
                f"{' and '.join(reasons)} (of ${breakdown['total_usd']:.4f} total), "
                f"and {ENV_VAR}=block refuses to enforce a budget on an estimate. "
                "Set it to 'count' or 'ignore' to serve these requests."
            )

        detail = f"Budget exceeded for {self.budget_period} period"
        notes = []
        if estimated_usd > 0:
            notes.append(
                f"${estimated_usd:.4f} booked from Headroom token estimates, "
                "not provider-reported usage"
            )
        if price_estimated_usd > 0:
            notes.append(
                f"${price_estimated_usd:.4f} priced using estimated pricing "
                "(no configured or catalog price for the model)"
            )
        if notes:
            detail += f" ({'; '.join(notes)})"
        return detail

    def _get_list_price(self, model: str) -> float | None:
        """Get list input price per 1M tokens for a model."""
        fixed_key = bounded_model_key(model, self._requests_by_model)
        if fixed_key in self._fixed_pricing_by_model:
            return self._fixed_pricing_by_model[fixed_key][0]
        litellm = _get_litellm_module()
        if litellm is None:
            return None
        try:
            from headroom.pricing.litellm_pricing import resolve_litellm_model

            resolved = resolve_litellm_model(model)
            info = litellm.model_cost.get(resolved, {})
            cost_per_token = info.get("input_cost_per_token")
            # An explicit catalog $0 is a price, not a missing price
            # (#3825 re-review): only an absent field reads as unpriced.
            if cost_per_token is None:
                return None
            return cost_per_token * 1_000_000
        except Exception as e:
            _warn_pricing_once("list_price", "Failed to get list price", model, e)
            return None

    def _get_output_price(self, model: str, *, long_context: bool = False) -> float | None:
        """Get the per-token completion price for a model, or None if unpriced.

        ``long_context`` selects the completion rate of the model's
        long-context tier where it publishes one (Sonnet 4.5 above 200K: 1.5x;
        Haiku 5.5 above 100K: 5x). The catalog read itself is
        :func:`headroom.pricing.counterfactual.resolve_output_rate`, the
        selector the savings history shares, so both surfaces price
        completion tokens in the same tier and an explicit $0 output
        rate books $0 rather than reading as unpriced (#3825 re-review).
        """
        fixed_key = bounded_model_key(model, self._requests_by_model)
        if fixed_key in self._fixed_pricing_by_model:
            return self._fixed_pricing_by_model[fixed_key][1] / 1_000_000
        try:
            from headroom.pricing.counterfactual import resolve_output_rate

            return resolve_output_rate(model, long_context=long_context)
        except Exception as e:
            _warn_pricing_once("output_price", "Failed to get output price", model, e)
            return None

    def _write_cost_usd(self, model: str, w5m_price: float, w1h_price: float) -> float:
        """Dollar cost of ``model``'s cache writes, split by the TTL they used.

        The 1h count is what the provider reported explicitly; everything else
        in the write total is 5m, which is the TTL a request gets when it does
        not ask for the extended one. Clamped so a 1h count exceeding the total
        (a malformed or partial usage frame) cannot manufacture negative 5m
        tokens and refund money.

        Previously all writes were charged the 5m rate, which under-bills a 1h
        write by 60% of its premium — and, because this is the denominator the
        savings percentages are taken against, quietly flattered every ratio on
        a session using the extended TTL.
        """
        total = max(0, self._api_cache_write_by_model.get(model, 0))
        w1h = min(max(0, self._api_cache_write_1h_by_model.get(model, 0)), total)
        w5m = total - w1h
        return w5m * w5m_price + w1h * w1h_price

    def _book_folded_usd(
        self,
        model: str,
        *,
        long_context: bool,
        tokens_saved: int,
        tokens_sent: int,
        cache_read: int,
        write: int,
        write_5m: int,
        write_1h: int,
        uncached: int,
        output: int,
        selected_pricing: tuple[float, float] | None = None,
        replayed_saved: int = 0,
        savings_long_context: bool = False,
    ) -> tuple[float | None, float | None, float | None]:
        """Price one request whose label was folded, with the read-time formulas.

        ``selected_pricing`` is the per-1M (input, output) price the ledger
        just booked for this request (operator override or unknown-model
        fallback). When set, the folded dollars use it -- the provider's 50%
        cache-read convention, writes at list -- instead of re-resolving the
        catalog, so the card and the ledger cannot disagree about a folded
        label (#3825). When None the request priced from the catalog and the
        existing catalog lookups below still apply.

        ``long_context`` is the tier the request was billed in.
        ``savings_long_context`` is the tier its uncompressed prompt would have
        been billed in, which is the one the removed tokens are valued at.
        ``replayed_saved`` is the share of the savings an earlier turn already
        removed; it prices as cached-prefix content instead of live zone.
        """
        prices: tuple[float, float, float, float] | None
        out_price: float | None
        if selected_pricing is not None:
            input_per_1m, output_per_1m = selected_pricing
            input_price = input_per_1m / 1_000_000
            prices = (0.5 * input_price, input_price, input_price, input_price)
            out_price = output_per_1m / 1_000_000
        else:
            prices = self._get_cache_prices(model)
            out_price = self._get_output_price(model, long_context=long_context)
        booked_input_usd: float | None = None
        booked_read_usd: float | None = None
        booked_output_usd: float | None = None
        if prices:
            cr_price, w5_price, w1h_price, uncached_price = prices
            if cache_read + write + uncached > 0:
                w1h = min(max(0, write_1h), write)
                booked_read_usd = cache_read * cr_price
                booked_input_usd = (
                    booked_read_usd
                    + (write - w1h) * w5_price
                    + w1h * w1h_price
                    + uncached * uncached_price
                )
            else:
                booked_read_usd = 0.0
                booked_input_usd = tokens_sent * uncached_price
            self._folded_input_usd += booked_input_usd
            self._folded_savings_usd += (tokens_saved + replayed_saved) * uncached_price
        if out_price:
            booked_output_usd = max(0, output) * out_price
            self._folded_output_usd += booked_output_usd
        # Cache-aware compression savings: same buckets and same price lookups
        # as the record-time maps and stats() use. Tool-schema savings are
        # priced per request in record_tokens, folded or not.
        if tokens_saved > 0:
            _r, c5, c1, cl = _bucket_by_cache_mix(
                tokens_saved,
                cache_read_tokens=0,
                cache_write_tokens=write,
                cache_write_5m_tokens=write_5m,
                cache_write_1h_tokens=write_1h,
                uncached_tokens=uncached,
                region="live_zone",
            )
            ca = (
                prices
                if selected_pricing is not None
                else self._get_cache_prices(
                    model, long_context=savings_long_context, for_billing=False
                )
            )
            if ca:
                self._folded_cache_aware_savings_usd += c5 * ca[1] + c1 * ca[2] + cl * ca[3]
        if replayed_saved > 0 and cache_read + write + uncached > 0:
            rd, r5, r1, rl = _bucket_by_cache_mix(
                replayed_saved,
                cache_read_tokens=cache_read,
                cache_write_tokens=write,
                cache_write_5m_tokens=write_5m,
                cache_write_1h_tokens=write_1h,
                uncached_tokens=uncached,
                region="history",
            )
            rp = (
                prices
                if selected_pricing is not None
                else self._get_cache_prices(
                    model, long_context=savings_long_context, for_billing=False
                )
            )
            if rp:
                self._folded_cache_aware_savings_usd += (
                    rd * rp[0] + r5 * rp[1] + r1 * rp[2] + rl * rp[3]
                )
        return booked_input_usd, booked_read_usd, booked_output_usd

    def _get_cache_prices(
        self,
        model: str,
        *,
        long_context: bool = False,
        for_billing: bool = True,
        include_fixed: bool = True,
    ) -> tuple[float, float, float, float] | None:
        """Per-token prices for (cache read, 5m write, 1h write, uncached input).

        ``None`` when pricing is unavailable. Delegates to
        :func:`headroom.pricing.counterfactual.resolve_rates`, which is the one
        place cache rates are resolved — for the live cost card here, the
        persisted tracker, and the durable ledger alike, so the three cannot
        drift apart again.

        ``for_billing`` resolves missing cache catalog rates through LiteLLM's
        billing calculator. Savings consumers opt out to keep the resolver's
        counterfactual estimates.

        ``include_fixed`` (default True) lets a provider-resolved or fallback
        price recorded for the model stand in for the catalog. Pass False to
        ask the catalog alone -- the fallback gate in ``record_tokens`` needs
        that, so a price recorded for an earlier request cannot make a
        still-unpriced model look catalog-priced.

        The 1h write rate is new: LiteLLM publishes it per model as
        ``cache_creation_input_token_cost_above_1hr`` (Sonnet: 2.00x base), and
        where a row omits it the structural multiplier in
        ``headroom.pricing.cache_ttl`` derives it. Previously every 1h write was
        priced at the 5m rate.

        ``long_context`` picks the model's long-context tier for each rate,
        falling back per rate to the base one for a model that publishes no
        long-context price.

        Imported at call time: ``headroom.pricing`` eagerly imports litellm
        (~4s) and this module is on the proxy's startup path.
        """
        fixed_key = bounded_model_key(model, self._requests_by_model)
        if include_fixed and fixed_key in self._fixed_pricing_by_model:
            input_price = self._fixed_pricing_by_model[fixed_key][0] / 1_000_000
            return (0.5 * input_price, input_price, input_price, input_price)

        try:
            from headroom.pricing.counterfactual import resolve_rates

            rates = resolve_rates(model, long_context=long_context, for_billing=for_billing)
        except Exception as e:
            _warn_pricing_once("cache_rates", "Failed to resolve cache rates", model, e)
            return None
        # ``None`` means the catalog has no row for the model at all. A row
        # whose input price is legitimately 0.0 (a free model) resolves to
        # all-zero rates, not None -- collapsing those to None here would
        # make a free model look unpriced and let the record path invent
        # fallback charges for it (#3825).
        if rates is None:
            return None
        return (rates.read, rates.write_5m, rates.write_1h, rates.uncached)

    def totals(self) -> tuple[int, float]:
        """Return just ``(total_input_tokens, total_input_cost_usd)``.

        The same two numbers ``stats()`` reports, computed without the rest of
        it. ``stats()`` is called once per request by the metrics path, which
        reads exactly these two fields and discards ``per_model``,
        ``savings_usd``, ``cost_with_headroom_usd`` and — the expensive one —
        ``budget_basis``, whose ``period_cost_breakdown()`` walks up to 31 days
        of retained cost records. MEASURED 2.8ms at 20k records and 13.6ms at
        100k, on the event loop and holding the metrics lock, so it degraded
        with proxy uptime rather than with load.

        This loop is over models, not records, so it is bounded by how many
        models a deployment talks to.
        """
        total_input_tokens = 0
        cost_with_headroom = 0.0
        for model in self._tokens_saved_by_model:
            sent = self._tokens_sent_by_model.get(model, 0)
            cr = self._api_cache_read_by_model.get(model, 0)
            cw = self._api_cache_write_by_model.get(model, 0)
            uncached = self._api_uncached_by_model.get(model, 0)
            total_input_tokens += sent

            if model in self._input_spend_by_model:
                cost_with_headroom += self._input_spend_by_model[model]
                continue

            prices = self._get_cache_prices(model)
            if prices:
                cr_price, cw5_price, cw1h_price, uncached_price = prices
                if cr + cw + uncached > 0:
                    cost_with_headroom += (
                        cr * cr_price
                        + self._write_cost_usd(model, cw5_price, cw1h_price)
                        + uncached * uncached_price
                    )
                else:
                    cost_with_headroom += sent * uncached_price
        return total_input_tokens, round(cost_with_headroom + self._folded_input_usd, 4)

    def stats(self) -> dict:
        """Get token statistics per model."""
        per_model = {}
        total_saved = 0
        total_compression_saved = 0
        total_tool_saved = 0
        # A model may have tool savings and no compression savings at all (every
        # turn deferral-only), so iterate the union — keying off
        # ``_tokens_saved_by_model`` alone would drop such a model from the table
        # entirely rather than merely under-report it.
        for model in sorted(set(self._tokens_saved_by_model) | set(self._tool_saved_by_model)):
            if model.startswith("passthrough:"):
                continue
            compression_saved = self._tokens_saved_by_model.get(model, 0)
            tool_saved = self._tool_saved_by_model.get(model, 0)
            # What the "Tokens Saved" column means: everything Headroom kept off
            # the wire for this model. The two components stay addressable beside
            # it so a caller can show the split.
            saved = compression_saved + tool_saved
            sent = self._tokens_sent_by_model.get(model, 0)
            reqs = self._requests_by_model.get(model, 0)
            total_saved += saved
            total_compression_saved += compression_saved
            total_tool_saved += tool_saved
            per_model[model] = {
                "requests": reqs,
                "tokens_saved": saved,
                "compression_tokens_saved": compression_saved,
                "tool_tokens_saved": tool_saved,
                "tokens_sent": sent,
                "cache_write_5m_tokens": self._api_cache_write_5m_by_model.get(model, 0),
                "cache_write_1h_tokens": self._api_cache_write_1h_by_model.get(model, 0),
                # Deferred schemas were never in ``sent``, so ``saved + sent`` is
                # still the pre-Headroom volume with the wider numerator.
                "reduction_pct": round(saved / (saved + sent) * 100, 1)
                if (saved + sent) > 0
                else 0,
            }

        # Compute actual input cost using API-reported cache breakdown and
        # LiteLLM's per-category pricing (cache reads discounted, writes at
        # premium, uncached at list). Falls back to list price when cache
        # data is unavailable.
        cost_with_headroom = 0.0
        total_billed_input_tokens = 0
        total_input_tokens = 0
        for model in self._tokens_saved_by_model:
            if model.startswith("passthrough:"):
                continue
            saved = self._tokens_saved_by_model[model]
            sent = self._tokens_sent_by_model.get(model, 0)
            cr = self._api_cache_read_by_model.get(model, 0)
            cw = self._api_cache_write_by_model.get(model, 0)
            uncached = self._api_uncached_by_model.get(model, 0)
            total_input_tokens += sent

            if model in self._input_spend_by_model:
                cost_with_headroom += self._input_spend_by_model[model]
                total_billed_input_tokens += cr + cw + uncached or sent
                continue

            prices = self._get_cache_prices(model)
            if prices:
                cr_price, cw5_price, cw1h_price, uncached_price = prices
                if cr + cw + uncached > 0:
                    # Use API's real cache breakdown with LiteLLM pricing,
                    # writes split by the TTL they were actually written at.
                    model_cost = (
                        cr * cr_price
                        + self._write_cost_usd(model, cw5_price, cw1h_price)
                        + uncached * uncached_price
                    )
                    billed_tokens = cr + cw + uncached
                else:
                    # No cache data from API — fall back to list price
                    model_cost = sent * uncached_price
                    billed_tokens = sent
                cost_with_headroom += model_cost
                total_billed_input_tokens += billed_tokens

        cost_with_headroom += self._folded_input_usd
        # Compression savings: each request's saved tokens were valued at
        # record time at that request's selected list input price and booked
        # into ``_savings_usd_by_model`` (folded labels into
        # ``_folded_savings_usd``). Simple, monotonic, and transparent — and
        # immune to later price changes, which read-time pricing was not:
        # it repriced all accumulated savings at the latest stored rate
        # (#3825). Budget enforcement reads this figure, so it stays as-is;
        # the cache-aware valuation below is reported alongside it.
        savings_usd = self._folded_savings_usd + sum(self._savings_usd_by_model.values())

        # Completion spend. The input-only figure above is what a budget and the
        # per-model table want; a card that says "$X spent" has to include the
        # tokens the model emitted, or the spend it shows isn't the bill.
        output_cost_usd = self._folded_output_usd
        for (model, long_context), out_tokens in self._output_tokens_by_tier.items():
            if model in self._output_spend_by_model:
                continue
            price = self._get_output_price(model, long_context=long_context)
            if price:
                output_cost_usd += out_tokens * price
        # Spend captured at record time (fixed/override/catalog rates) is added
        # once per model: the tier loop above skips those models, so without
        # this their completion dollars never reached the card (#3825: the
        # completion test showed $0 instead of $0.30).
        output_cost_usd += sum(self._output_spend_by_model.values())

        # Compression savings priced at the rate the removed tokens would have
        # been billed at: live-zone content, so the provider's cache-write rate
        # for the share that would have been cached on this turn and list for
        # the rest, at the context tier the request was billed in. Flat list
        # pricing (``savings_usd``) ignores both. Reported separately so budget
        # enforcement keeps its monotonic list-priced basis; the dashboard's
        # cost card prefers this one. Booked per request at record time (see
        # ``_cache_aware_savings_usd_by_model``), plus the tier-crossing
        # premium booked the same way.
        cache_aware_savings_usd = (
            self._folded_cache_aware_savings_usd
            + sum(self._cache_aware_savings_usd_by_model.values())
            + self._tier_crossing_premium_usd
        )

        # Tool-schema deferral, priced CACHE-AWARE rather than flat at list:
        # had the schemas shipped they would have been part of the same prefix
        # as the rest of the request — cold-written once at the provider's
        # cache-write rate, read at its cache-read rate on warm turns, and
        # re-written on TTL expiry. Each request's schema tokens were bucketed
        # at record time against that request's observed mix, READ-FIRST: the
        # schemas sit ahead of every cache breakpoint, so a warm turn's are
        # entirely a cache read rather than a pro-rata slice that would hand
        # them a write premium they never paid. Expiry cycles still come from
        # real traffic (an expired window is a write-heavy request) instead of
        # being modelled.
        # Priced per request in record_tokens with the savings tracker's own
        # call, never a hardcoded multiplier. Reported as its OWN key rather
        # than widening ``savings_usd``: that figure feeds budget enforcement,
        # and the session summary widens the cost card from this key instead.
        from headroom.pricing.counterfactual import weakest_basis

        tool_savings_usd = sum(
            usd
            for model, usd in self._tool_savings_usd_by_model.items()
            if not model.startswith("passthrough:")
        )
        # A model the tracker cannot price adds nothing to spend, yet its tool
        # savings are estimated; a percentage against that spend is inflated.
        spend_complete = not self._savings_outran_spend

        return {
            # Sum of the per-model rows above, so the payload reconciles with
            # itself. ``savings_usd`` below is deliberately NOT widened: tool
            # deferral is already priced by SavingsTracker, and this tracker's
            # dollars feed budget enforcement — counting it in both places would
            # double-book the saving against a budget.
            "total_tokens_saved": total_saved,
            "total_compression_tokens_saved": total_compression_saved,
            "total_tool_tokens_saved": total_tool_saved,
            "total_input_tokens": total_input_tokens,
            "total_input_cost_usd": round(cost_with_headroom, 4),
            "cache_write_5m_tokens": sum(
                tokens
                for model, tokens in self._api_cache_write_5m_by_model.items()
                if not model.startswith("passthrough:")
            ),
            "cache_write_1h_tokens": sum(
                tokens
                for model, tokens in self._api_cache_write_1h_by_model.items()
                if not model.startswith("passthrough:")
            ),
            "per_model": per_model,
            # Input-only, unchanged: budgets, the per-model table and the
            # persistent savings tracker all read it as input spend.
            "cost_with_headroom_usd": round(cost_with_headroom, 4),
            "output_cost_usd": round(output_cost_usd, 4),
            # What the session actually cost, input + output.
            "total_cost_usd": round(cost_with_headroom + output_cost_usd, 4),
            "savings_usd": round(savings_usd, 4),
            "cache_aware_savings_usd": round(cache_aware_savings_usd, 4),
            "tool_savings_usd": round(tool_savings_usd, 4),
            # Weakest basis behind ``tool_savings_usd`` (see
            # headroom.pricing.counterfactual), e.g. ``fallback+provider-ratio``
            # for a model newer than the price table.
            "tool_savings_basis": weakest_basis(self._tool_savings_basis),
            # False when tool savings were estimated for traffic whose spend
            # could not be priced: a percentage against this spend would be
            # inflated (an unpriced-only session would read 100%).
            "spend_complete": spend_complete,
            # Budget config passthrough — surfaces in /stats["cost"] so
            # `headroom doctor` can report whether a budget is set.
            "budget_limit_usd": self.budget_limit_usd,
            "budget_period": self.budget_period,
            "budget_estimated_basis": self.estimated_basis_policy,
            # Period spend split by input-count provenance, so estimate-derived
            # spend stays separable from provider-reported spend (#2713).
            "budget_basis": self.period_cost_breakdown(),
        }
