"""Durable proxy savings and display-session tracking.

Persists cumulative proxy compression savings plus a canonical display session
window to a local JSON file so historical charts and dashboard session stats
survive proxy restarts and can be shared by multiple Headroom frontends.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from csv import DictWriter
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
from typing import Any

from headroom import paths as _paths
from headroom.fileperms import open_owner_only
from headroom.log_safety import WarnOnce, describe_exception, safe_id
from headroom.offline import pin_litellm_cost_map_local
from headroom.price_table_generation import complete_prices, generation_cached
from headroom.proxy import project_name_policy
from headroom.proxy.persistent_metrics import (
    MAX_LABEL_LENGTH,
    PersistentMetricsState,
    bounded_model_key,
)
from headroom.proxy.session_policy import sanitize_session_id

# fcntl is Unix-only; on Windows we skip cross-process locking.
fcntl: Any | None = None
try:
    import fcntl as _fcntl

    fcntl = _fcntl
    _HAS_FCNTL = True
except ImportError:
    _HAS_FCNTL = False

PROJECT_NAME_MAX_LENGTH = project_name_policy.PROJECT_NAME_MAX_LENGTH
sanitize_project_name = project_name_policy.sanitize_project_name

logger = logging.getLogger(__name__)

_CO2_MODEL_WH_PER_TOKEN: dict[str, float] = {
    "claude-opus": 0.0005,
    "claude-sonnet": 0.0003,
    "claude-haiku": 0.00008,
    "gpt-4": 0.0004,
    "gpt-4o": 0.0003,
    "gpt-4o-mini": 0.00008,
    "o1": 0.0006,
    "o3": 0.0006,
    "gemini-1.5-pro": 0.0003,
    "gemini-1.5-flash": 0.00008,
}
_CO2_DEFAULT_WH_PER_TOKEN = 0.0002
_CO2_CARBON_INTENSITY_KG_PER_KWH = 0.4


def estimate_co2_saved_mg(tokens_saved: int, model: str = "") -> float:
    """Estimate CO2 saved in milligrams from avoided input tokens."""
    if tokens_saved <= 0:
        return 0.0

    model_lower = model.lower()
    wh_per_token = _CO2_DEFAULT_WH_PER_TOKEN
    for key, value in _CO2_MODEL_WH_PER_TOKEN.items():
        if key in model_lower:
            wh_per_token = value
            break

    grams_per_token = wh_per_token * _CO2_CARBON_INTENSITY_KG_PER_KWH
    return float(tokens_saved) * grams_per_token * 1000


HEADROOM_SAVINGS_PATH_ENV_VAR = _paths.HEADROOM_SAVINGS_PATH_ENV
DEFAULT_SAVINGS_DIR = ".headroom"
DEFAULT_SAVINGS_FILE = "proxy_savings.json"
# v6: ``compression_savings_usd`` changed BASIS (not shape). It now holds the
# cache-aware counterfactual — what the removed tokens would actually have been
# billed at, given the cache mix of the requests they came out of — instead of
# flat list price. ``compression_savings_list_usd`` carries the old list-priced
# figure alongside it as the upper bound.
#
# The basis flip is deliberately made in place rather than in a new field. The
# mix was never persisted, so pre-v6 dollars cannot be re-derived either way;
# a parallel field would have to be SEEDED from the same list-priced history and
# would blend exactly as much, only in a field nothing reads. Flipping in place
# means every existing surface (dashboard tiles, per-model table, per-project
# rows, the history chart) reports the right number with no change of its own.
# ``savings_basis_migrated_at`` records when the flip happened so a reader can
# tell which part of a lifetime total predates it.
SCHEMA_VERSION = 6
DEFAULT_MAX_HISTORY_POINTS = 5000
DEFAULT_MAX_PROJECTS = 50
DEFAULT_MAX_HISTORY_AGE_DAYS = 365
# Per-session savings attribution bounds. Sessions (one per harness run, from
# x-claude-code-session-id / x-headroom-session-id) are an order more numerous
# than projects, so the map is bounded two ways: a session idle longer than
# DEFAULT_SESSION_INACTIVITY_HOURS is evicted on the next recorded request (an
# agent session parked overnight resumes with the same id, so the window must
# outlive the 60-minute display-session rollover; one idle for a full day is
# finished), and the map is capped at DEFAULT_MAX_SESSIONS entries by evicting
# the least recently active, so a client cycling fresh ids cannot grow the
# persisted state without bound.
DEFAULT_MAX_SESSIONS = 256
DEFAULT_SESSION_INACTIVITY_HOURS = 24
# Retain recently expired sessions in a separate bounded merge base for one extra inactivity window so a sibling worker with buffered activity within 24h can still merge onto them after startup or an untagged save, while all lookup surfaces and persisted ``sessions`` hide expired rows immediately.
DEFAULT_SESSION_MERGE_BASE_HOURS = DEFAULT_SESSION_INACTIVITY_HOURS * 2
DEFAULT_MAX_RESPONSE_HISTORY_POINTS = 500
DEFAULT_DISPLAY_SESSION_INACTIVITY_MINUTES = 60
# Throttle for the negative-savings warning. The first one is immediate; after
# that a losing deployment gets one summary line per interval rather than one
# per request. Module-level indirection over the clock so tests can drive it.
NEGATIVE_SAVINGS_WARN_INTERVAL_S = 300.0
_monotonic = time.monotonic
DEFAULT_FALLBACK_INPUT_COST_PER_TOKEN = 3.0 / 1_000_000
# Blended output price used only when litellm cannot price the model.
DEFAULT_FALLBACK_OUTPUT_COST_PER_TOKEN = 15.0 / 1_000_000

#: Basis label for a total that has not priced a single request yet. Not one of
#: ``counterfactual``'s BASIS_* values on purpose: those all describe how a real
#: figure was derived, and "no figure yet" is not a derivation. Treated as
#: absent by :func:`_blend_basis`, so the first priced request sets the label
#: outright instead of being dragged down to it forever.
BASIS_UNKNOWN = "unknown"

#: Basis stamped on state migrated from a schema older than v6. Those dollars
#: were accumulated at flat list price and the cache mix that produced them was
#: never persisted, so they cannot be re-derived — the total stays honestly
#: labelled as containing list-priced history for the life of the install.
BASIS_LIST = "list"

LITELLM_AVAILABLE = importlib.util.find_spec("litellm") is not None
litellm: Any | None = None


def _blend_basis(existing: Any, incoming: Any) -> str:
    """Fold one request's pricing basis into a running total's label.

    A total is only as sound as its weakest contributing request, so this keeps
    the worst basis seen. ``BASIS_UNKNOWN`` means "nothing priced yet" and is
    replaced outright rather than treated as the weakest — otherwise a fresh
    install would report ``unknown`` forever after its first request.

    Ranking lives in ``counterfactual``; importing it here is deferred for the
    same startup reason as ``estimate_request_savings_usd``, and a missing
    incoming label leaves the existing one alone.
    """
    incoming_label = str(incoming or "").strip()
    existing_label = str(existing or "").strip() or BASIS_UNKNOWN
    if not incoming_label:
        return existing_label
    if existing_label == BASIS_UNKNOWN:
        return incoming_label
    if incoming_label == existing_label:
        return existing_label
    try:
        from headroom.pricing.counterfactual import weakest_basis

        return weakest_basis(existing_label, incoming_label)
    except Exception:  # pragma: no cover - defensive; labelling must not raise
        return existing_label


def _get_litellm_module() -> Any | None:
    """Import LiteLLM only when cost metadata is requested."""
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


def get_default_savings_storage_path() -> str:
    """Return the configured savings storage path."""
    # Preserve legacy behavior: when HEADROOM_SAVINGS_PATH is set we return
    # the raw string exactly as supplied (no tilde expansion, no
    # path-separator normalization) to match prior behavior and existing tests.
    env_path = os.environ.get(HEADROOM_SAVINGS_PATH_ENV_VAR, "").strip()
    if env_path:
        return env_path
    return str(_paths.savings_path())


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _to_utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None

    normalized = value.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _bucket_start(timestamp: datetime, bucket: str) -> datetime:
    if bucket == "hour":
        return timestamp.replace(minute=0, second=0, microsecond=0)
    if bucket == "day":
        return timestamp.replace(hour=0, minute=0, second=0, microsecond=0)
    if bucket == "week":
        day_start = timestamp.replace(hour=0, minute=0, second=0, microsecond=0)
        return day_start - timedelta(days=day_start.weekday())
    if bucket == "month":
        return timestamp.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    raise ValueError(f"Unsupported savings history bucket: {bucket}")


def _coerce_int(value: Any, default: int = 0) -> int:
    # OverflowError: int(float("inf")) — json accepts bare Infinity, and a
    # corrupted state file must not crash proxy startup.
    try:
        return max(int(value), 0)
    except (TypeError, ValueError, OverflowError):
        return default


def _coerce_float(value: Any, default: float = 0.0) -> float:
    # NaN is absorbing under += — one poisoned value would brick an
    # accumulator forever, so reject non-finite values outright.
    try:
        coerced = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(coerced):
        return default
    return max(coerced, 0.0)


def _coerce_signed_float(value: Any, default: float = 0.0) -> float:
    """``_coerce_float`` without the zero floor, for quantities that can lose.

    The floor in ``_coerce_float`` is right for the things it mostly guards --
    token counts, input costs, cumulative totals -- none of which have a
    meaningful negative value. It is wrong for per-request compression savings,
    which genuinely go negative when a rewrite displaces tokens out of the
    cached prefix and they come back billed at the fresh-input rate. Flooring
    those reported a gain on a turn that lost money. Kept as a separate helper
    rather than a flag on ``_coerce_float`` so the callers that want a floor
    keep getting one by default.
    """

    try:
        coerced = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(coerced):
        return default
    return coerced


PROVIDER_UNKNOWN = "unknown"


def _normalize_provider(value: Any) -> str:
    """Normalize a provider label, falling back to a stable sentinel.

    History checkpoints persisted before per-provider attribution existed have
    no provider field, so they collapse into ``PROVIDER_UNKNOWN`` rather than
    silently dropping their savings from the per-provider breakdown.
    """
    if not isinstance(value, str):
        return PROVIDER_UNKNOWN
    cleaned = value.strip()
    return cleaned or PROVIDER_UNKNOWN


AGENT_UNKNOWN = "unknown"


def _normalize_agent(value: Any) -> str:
    """Normalize a client/agent label, falling back to a stable sentinel.

    The agent is the harness classified from User-Agent / X-Client
    (claude-code, codex, opencode, grok_build, ...). Checkpoints persisted
    before per-agent attribution existed have no agent field and collapse
    into ``AGENT_UNKNOWN``.
    """
    if not isinstance(value, str):
        return AGENT_UNKNOWN
    cleaned = value.strip()
    return cleaned or AGENT_UNKNOWN


MODEL_UNKNOWN = "unknown"


def _empty_cache_delta() -> dict[str, Any]:
    """Zeroed cache fields for a rollup bucket or one of its breakdowns.

    ``cache_read_cost_usd_delta`` is None when any contributing checkpoint's
    reads could not be priced (see ``_build_rollup``).
    """
    return {
        "cache_read_tokens_delta": 0,
        "cache_savings_usd_delta": 0.0,
        "cache_read_cost_usd_delta": 0.0,
    }


def _normalize_model(value: Any) -> str:
    """Normalize a model label, falling back to a stable sentinel.

    History checkpoints persisted before per-model attribution existed have
    no model field, so they collapse into ``MODEL_UNKNOWN`` rather than
    silently dropping their savings from the per-model breakdown.
    """
    if not isinstance(value, str):
        return MODEL_UNKNOWN
    cleaned = value.strip()
    return cleaned or MODEL_UNKNOWN


# `_resolve_litellm_model` is called on every savings-tracking update (i.e.
# every request), and `model` is client-controlled — it comes straight off
# the request body. For a model LiteLLM can't price (a custom / local /
# gateway name), the uncached fallback below calls `litellm.cost_per_token`
# purely to probe resolvability, which prints LiteLLM's noisy "Provider
# List: https://docs.litellm.ai/docs/providers" banner on every failed probe
# (#2851). Cache the resolution per model name so that probe runs at most
# once per distinct model — bounded, not a plain dict: a request-facing
# proxy must not let a caller grow an unbounded cache for free by sending a
# fresh model string on every request. `maxsize` caps memory; LRU eviction
# means a model that stops being sent eventually falls out and simply
# re-probes if it's ever sent again — never a correctness issue, only
# whether the probe (and its noisy failure banner) reruns.
_MODEL_RESOLUTION_CACHE_MAXSIZE = 256


@generation_cached(maxsize=_MODEL_RESOLUTION_CACHE_MAXSIZE)
def _resolve_litellm_model(model: str) -> str:
    """Resolve model name to one LiteLLM recognizes.

    Delegates to the shared alias-map-aware resolver in
    ``headroom.pricing.litellm_pricing`` so the persisted /stats-history funnel
    (PROXY $ SAVED tile + Historical Checkpoints) prices gateway aliases like
    "claude-opus" identically to the live /stats path. Uses the shared result
    only when it maps to a priced model_cost key; otherwise falls through to the
    bare-prefix logic below. Fail-soft: pricing never breaks bookkeeping.

    Bounded LRU cache, keyed by model name and price-table generation — see
    ``_MODEL_RESOLUTION_CACHE_MAXSIZE`` above. Tests that mock the LiteLLM
    module across calls with the same model name must call
    ``_resolve_litellm_model.cache_clear()`` between cases, or results from
    an earlier case leak in.
    """
    litellm = _get_litellm_module()
    if litellm is None:
        return model
    from headroom.pricing.litellm_pricing import call_litellm, resolve_litellm_model

    try:
        resolved = resolve_litellm_model(model)
        info = litellm.model_cost.get(resolved)
        if info and info.get("input_cost_per_token") is not None:
            return resolved
    except Exception as exc:
        logger.debug(
            "Shared litellm model resolution failed for model=%s: %s",
            safe_id(model),
            describe_exception(exc),
        )

    # litellm raises a bare Exception for a model it has not mapped, so this is
    # the narrowest catch that works. A miss means "not this spelling, try the
    # provider prefixes next". Runs once per model and table (cache above).
    try:
        call_litellm(litellm.cost_per_token, model=model, prompt_tokens=1, completion_tokens=0)
        return model
    except Exception as exc:
        logger.debug(
            "litellm cannot price model=%s as given: %s", safe_id(model), describe_exception(exc)
        )

    prefixes = {
        "claude-": "anthropic/",
        "gpt-": "openai/",
        "o1-": "openai/",
        "o3-": "openai/",
        "o4-": "openai/",
        "gemini-": "google/",
    }
    for pattern, prefix in prefixes.items():
        if model.startswith(pattern):
            candidate = f"{prefix}{model}"
            try:
                call_litellm(
                    litellm.cost_per_token,
                    model=candidate,
                    prompt_tokens=1,
                    completion_tokens=0,
                )
                return candidate
            except Exception:
                break

    return model


# An unpriced model (a local model, a gateway alias, a model newer than the
# bundled litellm) is an expected case, and the estimators below run on every
# request, so each model is logged once. Debug, not warning: proxy/cost.py
# already warns once per unpriceable model on the live path. Model names come
# from clients, so the guard is bounded like _resolve_litellm_model's cache.
_unpriced_models_logged = WarnOnce(_MODEL_RESOLUTION_CACHE_MAXSIZE, "unpriced models")


def _log_unpriced_model_once(model: str, field: str) -> None:
    if not logger.isEnabledFor(logging.DEBUG):
        return
    if _unpriced_models_logged.first(model, logger):
        logger.debug(
            "No litellm %s for model=%s; savings and cost use the fallback rate",
            field,
            safe_id(model),
        )


@complete_prices()
def _estimate_compression_savings_usd(model: str, tokens_saved: int) -> float:
    """Estimate compression savings in USD from saved input tokens."""
    litellm = _get_litellm_module()
    if tokens_saved <= 0:
        return 0.0
    if litellm is None:
        return float(tokens_saved) * float(DEFAULT_FALLBACK_INPUT_COST_PER_TOKEN)

    try:
        resolved = _resolve_litellm_model(model)
        info = litellm.model_cost.get(resolved, {})
        input_cost_per_token = info.get("input_cost_per_token")
        # Distinguish "price unknown" (missing key → fall back) from a model that
        # is legitimately free (input_cost_per_token == 0.0). `if not ...` treated
        # a real 0.0 as unavailable and billed the $3/M fallback — phantom savings
        # for a model that costs nothing.
        if input_cost_per_token is None:
            _log_unpriced_model_once(model, "input_cost_per_token")
            return float(tokens_saved) * float(DEFAULT_FALLBACK_INPUT_COST_PER_TOKEN)
        return float(tokens_saved) * float(input_cost_per_token)
    except Exception as exc:
        logger.debug(
            "Compression savings priced at the fallback rate for model=%s: %s",
            safe_id(model),
            describe_exception(exc),
        )
        return float(tokens_saved) * float(DEFAULT_FALLBACK_INPUT_COST_PER_TOKEN)


@complete_prices()
def _estimate_output_savings_usd(model: str, tokens_saved: int) -> float:
    """Estimate output-shaping savings in USD from saved *output* tokens.

    Mirrors ``_estimate_compression_savings_usd`` but prices at the model's
    output rate, since the shaper reduces generated (output) tokens, not input.
    """
    litellm = _get_litellm_module()
    if tokens_saved <= 0:
        return 0.0
    if litellm is None:
        return float(tokens_saved) * float(DEFAULT_FALLBACK_OUTPUT_COST_PER_TOKEN)
    try:
        resolved = _resolve_litellm_model(model)
        info = litellm.model_cost.get(resolved, {})
        output_cost_per_token = info.get("output_cost_per_token")
        # Distinguish "price unknown" (missing key -> fall back to the estimate)
        # from a model that is legitimately free (output_cost_per_token == 0.0).
        # `if not ...` treated a real 0.0 as unavailable and billed the fallback
        # rate -> phantom output savings for a model that costs nothing. Mirrors
        # the fix already applied to `_estimate_compression_savings_usd`.
        if output_cost_per_token is None:
            _log_unpriced_model_once(model, "output_cost_per_token")
            return float(tokens_saved) * float(DEFAULT_FALLBACK_OUTPUT_COST_PER_TOKEN)
        return float(tokens_saved) * float(output_cost_per_token)
    except Exception as exc:
        logger.debug(
            "Output savings priced at the fallback rate for model=%s: %s",
            safe_id(model),
            describe_exception(exc),
        )
        return float(tokens_saved) * float(DEFAULT_FALLBACK_OUTPUT_COST_PER_TOKEN)


def _estimate_output_cost_usd(model: str, output_tokens: int) -> float:
    """Estimate what EMITTED output tokens cost, at the model's output rate.

    Same rate table as ``_estimate_output_savings_usd``, which prices the
    tokens the shaper kept the model from emitting; this prices the ones it
    did emit. Split out so the call sites read as spend and saving rather than
    one function doing double duty.
    """
    return _estimate_output_savings_usd(model, output_tokens)


@complete_prices()
def _estimate_cache_savings_usd(model: str, cache_read_tokens: int) -> float:
    """Estimate cache-read savings in USD — the discount delta vs list price.

    Cache reads bill at the provider's discounted rate, so the saving per token
    is ``input_cost_per_token - cache_read_input_token_cost``. Unknown models
    price as 0.0 (fail open); tokens still accumulate. An unavailable litellm
    falls back to ``DEFAULT_FALLBACK_INPUT_COST_PER_TOKEN``, matching
    ``_estimate_input_cost_usd``/``_estimate_compression_savings_usd`` — otherwise
    cache_savings_usd silently reads as $0 forever on any install without
    litellm.

    Deliberately diverges from ``proxy/cost.py``'s session-scoped provider
    multipliers (``_CACHE_ECONOMICS``): this lifetime figure follows the
    per-model litellm pricing the rest of this module already uses.
    """
    litellm = _get_litellm_module()
    if cache_read_tokens <= 0:
        return 0.0
    if litellm is None:
        return float(cache_read_tokens) * float(DEFAULT_FALLBACK_INPUT_COST_PER_TOKEN)

    try:
        resolved = _resolve_litellm_model(model)
        info = litellm.model_cost.get(resolved, {})
        input_cost_per_token = info.get("input_cost_per_token")
        if not input_cost_per_token:
            return 0.0
        cache_read_cost = info.get("cache_read_input_token_cost", input_cost_per_token)
        discount = float(input_cost_per_token) - float(cache_read_cost)
        if discount <= 0:
            return 0.0
        return float(cache_read_tokens) * discount
    except Exception as exc:
        logger.debug(
            "Cache savings pricing failed for model=%s; booking 0: %s",
            safe_id(model),
            describe_exception(exc),
        )
        return 0.0


def estimate_request_savings_usd(
    model: str,
    *,
    compression_tokens_saved: int = 0,
    replayed_tokens_saved: int = 0,
    tool_schema_tokens_saved: int = 0,
    output_tokens_saved: int = 0,
    output_tokens: int = 0,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_write_5m_tokens: int = 0,
    cache_write_1h_tokens: int = 0,
    uncached_input_tokens: int = 0,
    cache_inferred: bool = False,
    local_input_tokens: int = 0,
    provider: str | None = None,
) -> dict[str, Any]:
    """Price one request's distinct savings layers for external telemetry.

    The layers stay separate because provider-cache benefit is not caused by
    compression, and extension attribution can be explanatory rather than
    additive.

    The two input-side layers are priced CACHE-AWARE, each against the region of
    the request it actually came out of (see
    :mod:`headroom.pricing.counterfactual`):

    * ``compression`` — live-zone content, which was never a cache read.
      ``replayed_tokens_saved`` is the share of ``compression_tokens_saved``
      that an earlier turn of the same conversation already removed. It is
      priced as conversation history against this request's own cache mix: a
      read to the extent the request was read from cache. With no mix it earns
      nothing, because a read cannot be told from a re-write.
    * ``tool_schema`` — prefix content, which on a warm turn was *entirely* a
      cache read.

    Both also report a ``*_list`` companion: the same tokens at flat list price.
    That is the upper bound, the figure this function used to return for both
    layers, and what budget enforcement keeps consuming because it is monotonic
    in tokens and needs no provider cooperation. ``basis`` says how sound the
    cache-aware numbers are — see the BASIS_* constants.

    Passing no cache breakdown at all is fully supported and is what every
    non-reporting harness and the MCP tool path do: the effective figures then
    equal the list figures and ``basis`` reads ``no-mix``.
    """

    # Imported at CALL time, not module scope. `headroom.pricing.__init__`
    # eagerly imports litellm, which measures 4.1s — and savings_tracker is
    # imported during proxy startup, so a module-level import here would put
    # that on every boot. No request can be priced without litellm anyway, so
    # deferring to the first priced request costs nothing and keeps startup
    # unchanged. Repeat calls are a `sys.modules` dict hit. Same idiom as
    # `_resolve_litellm_model` below.
    from headroom.pricing.counterfactual import (
        CacheMix,
        PricedSavings,
        Region,
        long_context_premium_avoided_usd,
        long_context_threshold,
        price_deferred_tool_savings,
        price_savings,
        weakest_basis,
    )

    mix = CacheMix.from_usage(
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        cache_write_5m_tokens=cache_write_5m_tokens,
        cache_write_1h_tokens=cache_write_1h_tokens,
        uncached_input_tokens=uncached_input_tokens,
        cache_inferred=cache_inferred,
    )
    threshold = long_context_threshold(model)
    long_context = mix.is_long_context(local_tokens=local_input_tokens, threshold=threshold)
    # Compression that kept the prompt under the threshold avoided the long
    # card on the whole request: the removed tokens are priced at that card,
    # and the forwarded input and generated output premiums are added on top.
    # Decided on the billed count where the provider reported one, since its
    # tier is what the premium is avoided against; the local count stands in
    # only without a breakdown. A local count already over the threshold must
    # not rule out a crossing the billed prompt made.
    forwarded = mix.billed if mix.has_signal() else max(_coerce_int(local_input_tokens), 0)
    crossed = (
        forwarded <= threshold
        and forwarded + max(_coerce_int(compression_tokens_saved), 0) > threshold
    )

    def _price(tokens: Any, region: Region, *, long_tier: bool) -> PricedSavings:
        return price_savings(
            max(_coerce_int(tokens), 0),
            model=model,
            mix=mix,
            region=region,
            long_context=long_tier,
            provider=provider,
            # The blended rate the flat estimators fall back to. For a model the
            # catalog lacks, it is split by the model family's cache ratios when
            # the request reported a cache breakdown, and charged flat otherwise.
            fallback_rate_per_token=DEFAULT_FALLBACK_INPUT_COST_PER_TOKEN,
        )

    compression_tokens = max(_coerce_int(compression_tokens_saved), 0)
    replayed_tokens = min(max(_coerce_int(replayed_tokens_saved), 0), compression_tokens)
    compression = _price(
        compression_tokens - replayed_tokens, Region.LIVE_ZONE, long_tier=long_context or crossed
    )
    tool_schema = price_deferred_tool_savings(
        max(_coerce_int(tool_schema_tokens_saved), 0),
        model=model,
        mix=mix,
        provider=provider,
        fallback_rate_per_token=DEFAULT_FALLBACK_INPUT_COST_PER_TOKEN,
    )
    # Same tier as the fresh share: the uncompressed prompt would have carried
    # both across the threshold.
    replayed = _price(replayed_tokens, Region.HISTORY, long_tier=long_context or crossed)
    compression_usd = compression.usd + (replayed.usd if mix.has_signal() else 0.0)
    if crossed:
        compression_usd += long_context_premium_avoided_usd(
            model,
            mix,
            local_tokens=local_input_tokens,
            output_tokens=output_tokens,
            provider=provider,
        )

    return {
        "compression": compression_usd,
        "compression_list": compression.usd_list + replayed.usd_list,
        "tool_schema": tool_schema.usd,
        "tool_schema_list": tool_schema.usd_list,
        "output_shaping": _estimate_output_savings_usd(
            model, max(_coerce_int(output_tokens_saved), 0)
        ),
        "provider_cache": _estimate_cache_savings_usd(
            model, max(_coerce_int(cache_read_tokens), 0)
        ),
        # An aggregate is only as sound as its weakest input, so a request whose
        # tool-schema layer priced from the catalog but whose compression layer
        # had no mix to work with reports the weaker of the two.
        "basis": weakest_basis(
            compression.basis if compression.tokens else None,
            replayed.basis if replayed.tokens else None,
            tool_schema.basis if tool_schema.tokens else None,
        ),
    }


@complete_prices()
def _estimate_input_cost_usd(
    model: str,
    input_tokens: int,
    *,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    uncached_input_tokens: int = 0,
    cache_inferred: bool = False,
) -> float:
    """Estimate input spend in USD for a request.

    Uses provider cache pricing when a complete cache breakdown is available and
    otherwise falls back to list-price input tokens. Inferred cache writes are
    the same tokens as uncached input, so they are not priced as a second bucket.
    """
    total_input_tokens = _coerce_int(input_tokens)
    cache_read = _coerce_int(cache_read_tokens)
    cache_write = 0 if cache_inferred else _coerce_int(cache_write_tokens)
    uncached = _coerce_int(uncached_input_tokens)

    # Prefer the breakdown when callers supply segmented token counts.
    # Never add `input_tokens` on top of the breakdown to avoid double-counting.
    use_breakdown = (cache_read + cache_write + uncached) > 0
    chargeable_tokens = (
        (cache_read + cache_write + uncached) if use_breakdown else total_input_tokens
    )
    if chargeable_tokens <= 0:
        return 0.0

    litellm = _get_litellm_module()
    # Keep exact provider pricing authoritative when available.
    # `litellm` can be present but lack an entry for the resolved model,
    # in which case we fall back to a blended rate instead of zeroing usage.
    if litellm is None:
        return float(chargeable_tokens) * float(DEFAULT_FALLBACK_INPUT_COST_PER_TOKEN)

    try:
        resolved = _resolve_litellm_model(model)
        info = litellm.model_cost.get(resolved, {})
        input_cost_per_token = info.get("input_cost_per_token")
        # A missing key means the model is unknown → fall back to a blended rate.
        # A present 0.0 means the model is free and must cost $0, not the fallback.
        if input_cost_per_token is None:
            _log_unpriced_model_once(model, "input_cost_per_token")
            return float(chargeable_tokens) * float(DEFAULT_FALLBACK_INPUT_COST_PER_TOKEN)

        if use_breakdown:
            cache_read_cost = info.get(
                "cache_read_input_token_cost",
                input_cost_per_token,
            )
            cache_write_cost = info.get(
                "cache_creation_input_token_cost",
                input_cost_per_token,
            )
            return (
                float(cache_read) * float(cache_read_cost)
                + float(cache_write) * float(cache_write_cost)
                + float(uncached) * float(input_cost_per_token)
            )

        return float(total_input_tokens) * float(input_cost_per_token)
    except Exception as exc:
        logger.debug(
            "Input cost priced at the fallback rate for model=%s: %s",
            safe_id(model),
            describe_exception(exc),
        )
        return float(chargeable_tokens) * float(DEFAULT_FALLBACK_INPUT_COST_PER_TOKEN)


def _normalize_history_entry(entry: Any) -> dict[str, Any] | None:
    """Normalize persisted history entries across schema shapes."""
    timestamp: datetime | None = None
    total_tokens_saved = 0
    compression_savings_usd = 0.0
    cache_read_tokens = 0
    cache_savings_usd = 0.0
    total_input_tokens = 0
    total_input_cost_usd = 0.0
    output_tokens_saved = 0
    output_tokens = 0
    output_savings_usd = 0.0
    tool_tokens_saved = 0
    tool_schema_savings_usd = 0.0
    total_output_cost_usd = 0.0
    provider = PROVIDER_UNKNOWN
    model = MODEL_UNKNOWN
    agent = AGENT_UNKNOWN

    if isinstance(entry, dict):
        timestamp = _parse_timestamp(entry.get("timestamp"))
        total_tokens_saved = _coerce_int(entry.get("total_tokens_saved"))
        compression_savings_usd = _coerce_signed_float(entry.get("compression_savings_usd"))
        # Older history points predate cache-savings tracking and omit these
        # keys entirely; default to 0/0.0 rather than raising or dropping the
        # entry, matching how every other field here handles legacy shapes.
        cache_read_tokens = _coerce_int(entry.get("cache_read_tokens"))
        cache_savings_usd = _coerce_float(entry.get("cache_savings_usd"))
        total_input_tokens = _coerce_int(entry.get("total_input_tokens"))
        total_input_cost_usd = _coerce_float(entry.get("total_input_cost_usd"))
        output_tokens_saved = _coerce_int(entry.get("output_tokens_saved"))
        output_tokens = _coerce_int(entry.get("output_tokens"))
        output_savings_usd = _coerce_float(entry.get("output_savings_usd"))
        tool_tokens_saved = _coerce_int(entry.get("tool_tokens_saved"))
        tool_schema_savings_usd = _coerce_float(entry.get("tool_schema_savings_usd"))
        total_output_cost_usd = _coerce_float(entry.get("total_output_cost_usd"))
        provider = _normalize_provider(entry.get("provider"))
        model = _normalize_model(entry.get("model"))
        agent = _normalize_agent(entry.get("agent"))
    elif isinstance(entry, list | tuple) and len(entry) >= 2:
        timestamp = _parse_timestamp(entry[0])
        total_tokens_saved = _coerce_int(entry[1])
        if len(entry) >= 3:
            compression_savings_usd = _coerce_signed_float(entry[2])
        if len(entry) >= 4:
            total_input_tokens = _coerce_int(entry[3])
        if len(entry) >= 5:
            total_input_cost_usd = _coerce_float(entry[4])
    else:
        return None

    if timestamp is None:
        return None

    return {
        "timestamp": _to_utc_iso(timestamp),
        "provider": provider,
        "model": model,
        "agent": agent,
        "total_tokens_saved": total_tokens_saved,
        "compression_savings_usd": round(compression_savings_usd, 6),
        "cache_read_tokens": cache_read_tokens,
        "cache_savings_usd": round(cache_savings_usd, 6),
        "total_input_tokens": total_input_tokens,
        "total_input_cost_usd": round(total_input_cost_usd, 6),
        "output_tokens_saved": output_tokens_saved,
        "output_tokens": output_tokens,
        "output_savings_usd": round(output_savings_usd, 6),
        "tool_tokens_saved": tool_tokens_saved,
        "tool_schema_savings_usd": round(tool_schema_savings_usd, 6),
        "total_output_cost_usd": round(total_output_cost_usd, 6),
    }


def _empty_display_session() -> dict[str, Any]:
    return {
        "requests": 0,
        "tokens_saved": 0,
        "compression_savings_usd": 0.0,
        "compression_savings_list_usd": 0.0,
        "savings_basis": BASIS_UNKNOWN,
        "tool_tokens_saved": 0,
        "tool_schema_savings_usd": 0.0,
        "cache_read_tokens": 0,
        "cache_savings_usd": 0.0,
        "total_input_tokens": 0,
        "total_input_cost_usd": 0.0,
        "savings_percent": 0.0,
        "started_at": None,
        "last_activity_at": None,
    }


def _empty_by_model_entry() -> dict[str, Any]:
    return {
        "requests": 0,
        # Message-level compression only. Kept as its own bucket rather than
        # widened in place, so the persisted meaning of an existing field never
        # changes under a reader that predates this.
        "tokens_saved": 0,
        # Tool-schema deferral, attributed to the model that benefited. This was
        # dropped on the floor: `record_request` was handed it and passed only
        # the message figure down, so a tool-heavy model read "0 tokens saved"
        # while the headline counted its deferral. Deferral is routinely the
        # larger half -- 589,206 of 625,277 in the report that prompted this.
        "tool_tokens_saved": 0,
        "compression_savings_usd": 0.0,
        "total_input_tokens": 0,
        "total_input_cost_usd": 0.0,
    }


def _empty_project_entry() -> dict[str, Any]:
    return {
        "requests": 0,
        "tokens_saved": 0,
        "compression_savings_usd": 0.0,
        "total_input_tokens": 0,
        "total_input_cost_usd": 0.0,
        "last_activity_at": None,
    }


def _normalize_projects(raw: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(raw, dict):
        return {}
    projects: dict[str, dict[str, Any]] = {}
    for name, entry in raw.items():
        cleaned_name = sanitize_project_name(name)
        if cleaned_name is None or not isinstance(entry, dict):
            continue
        normalized = _empty_project_entry()
        normalized["requests"] = _coerce_int(entry.get("requests"))
        normalized["tokens_saved"] = _coerce_int(entry.get("tokens_saved"))
        normalized["compression_savings_usd"] = round(
            _coerce_signed_float(entry.get("compression_savings_usd")), 6
        )
        normalized["total_input_tokens"] = _coerce_int(entry.get("total_input_tokens"))
        normalized["total_input_cost_usd"] = round(
            _coerce_float(entry.get("total_input_cost_usd")), 6
        )
        last_activity = _parse_timestamp(entry.get("last_activity_at"))
        normalized["last_activity_at"] = _to_utc_iso(last_activity) if last_activity else None
        projects[cleaned_name] = normalized
    if len(projects) > DEFAULT_MAX_PROJECTS:
        # Oversized persisted maps (hand-edited or future versions) would
        # otherwise shrink only one entry per recorded request.
        kept = sorted(
            projects.items(),
            key=lambda item: (item[1]["tokens_saved"], item[1]["last_activity_at"] or ""),
            reverse=True,
        )[:DEFAULT_MAX_PROJECTS]
        projects = dict(kept)
    return projects


def _empty_session_entry() -> dict[str, Any]:
    # Deliberately extends the project entry's shape (see _empty_project_entry) with internal local_input_tokens and first_activity_at fields; neither is emitted by _session_view.
    return {**_empty_project_entry(), "local_input_tokens": None, "first_activity_at": None}


def _normalize_sessions(raw: Any, *, expire_idle: bool = True) -> dict[str, dict[str, Any]]:
    """Sanitize a persisted per-session map, optionally enforcing bounds at load.

    Idle-expired sessions are dropped when ``expire_idle`` is true (startup
    load): a proxy that restarts after a day of downtime would otherwise
    re-carry every stale session until some other session happened to record
    again. Cross-worker merge callers pass ``expire_idle=False`` so inactivity
    and capacity limits run after combining disk rows with buffered deltas.
    Entries with no timestamp (hand-edited or foreign-written state) cannot be
    proven idle, so they are retained here and during idle sweeps, bounded by
    the cap below.
    """
    if not isinstance(raw, dict):
        return {}
    sessions: dict[str, dict[str, Any]] = {}
    idle_cutoff_iso = _to_utc_iso(_utc_now() - timedelta(hours=DEFAULT_SESSION_INACTIVITY_HOURS))
    for session_id, entry in raw.items():
        key = sanitize_session_id(session_id)
        if key is None or not isinstance(entry, dict):
            continue
        normalized = _empty_session_entry()
        normalized["requests"] = _coerce_int(entry.get("requests"))
        normalized["tokens_saved"] = _coerce_int(entry.get("tokens_saved"))
        normalized["compression_savings_usd"] = round(
            _coerce_signed_float(entry.get("compression_savings_usd")), 6
        )
        normalized["total_input_tokens"] = _coerce_int(entry.get("total_input_tokens"))
        normalized["total_input_cost_usd"] = round(
            _coerce_float(entry.get("total_input_cost_usd")), 6
        )
        raw_local = entry.get("local_input_tokens")
        normalized["local_input_tokens"] = (
            None if raw_local is None or isinstance(raw_local, bool) else _coerce_int(raw_local)
        )
        last_activity = _parse_timestamp(entry.get("last_activity_at"))
        normalized["last_activity_at"] = _to_utc_iso(last_activity) if last_activity else None
        first_activity = _parse_timestamp(entry.get("first_activity_at"))
        if first_activity is not None and last_activity is not None:
            normalized["first_activity_at"] = _to_utc_iso(min(first_activity, last_activity))
        else:
            normalized["first_activity_at"] = None
        if (
            expire_idle
            and normalized["last_activity_at"] is not None
            and normalized["last_activity_at"] < idle_cutoff_iso
        ):
            continue
        sessions[key] = normalized
    if expire_idle and len(sessions) > DEFAULT_MAX_SESSIONS:
        kept = sorted(
            sessions.items(),
            key=lambda item: item[1]["last_activity_at"] or "",
            reverse=True,
        )[:DEFAULT_MAX_SESSIONS]
        sessions = dict(kept)
    return sessions


def _session_view(entry: dict[str, Any]) -> dict[str, Any]:
    """Build the public response row for one session entry."""
    local_input = entry.get("local_input_tokens")
    if local_input is not None and not isinstance(local_input, bool):
        denom_input = _coerce_int(local_input)
        basis = "local"
    else:
        denom_input = _coerce_int(entry.get("total_input_tokens"))
        basis = "estimated"
    tokens_saved = _coerce_int(entry.get("tokens_saved"))
    total_before = tokens_saved + denom_input
    return {
        "requests": _coerce_int(entry.get("requests")),
        "tokens_saved": tokens_saved,
        "compression_savings_usd": entry.get("compression_savings_usd", 0.0),
        "total_input_tokens": _coerce_int(entry.get("total_input_tokens")),
        "total_input_cost_usd": entry.get("total_input_cost_usd", 0.0),
        "last_activity_at": entry.get("last_activity_at"),
        "savings_percent": round(
            (tokens_saved / total_before * 100) if total_before > 0 else 0.0, 2
        ),
        "savings_percent_basis": basis,
    }


def _stat_token_from_stat(st: os.stat_result) -> tuple[int, int, int, int]:
    """Build a change-detection token from an already-fetched stat result."""
    return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)


def _stat_token(path: Path) -> tuple[int, int, int, int] | None:
    """Cheap change detector for a persisted savings file."""
    try:
        st = path.stat()
    except OSError:
        return None
    return _stat_token_from_stat(st)


def _prune_idle_sessions(
    sessions: Mapping[str, dict[str, Any]],
    *,
    reference_time: datetime,
) -> dict[str, dict[str, Any]]:
    """Drop timestamped sessions idle past DEFAULT_SESSION_INACTIVITY_HOURS; retain undated rows."""
    idle_cutoff_iso = _to_utc_iso(
        reference_time - timedelta(hours=DEFAULT_SESSION_INACTIVITY_HOURS)
    )
    return {
        key: dict(entry)
        for key, entry in sessions.items()
        if entry.get("last_activity_at") is None or entry["last_activity_at"] >= idle_cutoff_iso
    }


@contextmanager
def _exclusive_file_lock(lock_path: Path) -> Iterator[None]:
    """Serialize cross-process read-merge-write cycles on POSIX."""
    if not _HAS_FCNTL or fcntl is None:
        yield
        return
    with open_owner_only(lock_path, "a", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _combine_session_entries(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
) -> dict[str, Any]:
    """Sum two contiguous session entries while preserving activity bounds and basis."""
    entry = _empty_session_entry()
    entry["requests"] = _coerce_int(left.get("requests")) + _coerce_int(right.get("requests"))
    entry["tokens_saved"] = _coerce_int(left.get("tokens_saved")) + _coerce_int(
        right.get("tokens_saved")
    )
    entry["compression_savings_usd"] = round(
        _coerce_signed_float(left.get("compression_savings_usd"))
        + _coerce_signed_float(right.get("compression_savings_usd")),
        6,
    )
    entry["total_input_tokens"] = _coerce_int(left.get("total_input_tokens")) + _coerce_int(
        right.get("total_input_tokens")
    )
    entry["total_input_cost_usd"] = round(
        _coerce_float(left.get("total_input_cost_usd"))
        + _coerce_float(right.get("total_input_cost_usd")),
        6,
    )
    left_local = left.get("local_input_tokens")
    right_local = right.get("local_input_tokens")
    if (
        left_local is not None
        and not isinstance(left_local, bool)
        and right_local is not None
        and not isinstance(right_local, bool)
    ):
        entry["local_input_tokens"] = _coerce_int(left_local) + _coerce_int(right_local)
    else:
        entry["local_input_tokens"] = None
    left_first = left.get("first_activity_at") or left.get("last_activity_at")
    right_first = right.get("first_activity_at") or right.get("last_activity_at")
    if left_first is not None and right_first is not None:
        entry["first_activity_at"] = min(left_first, right_first)
    else:
        entry["first_activity_at"] = left_first or right_first
    left_last = left.get("last_activity_at")
    right_last = right.get("last_activity_at")
    if left_last is not None and right_last is not None:
        entry["last_activity_at"] = max(left_last, right_last)
    else:
        entry["last_activity_at"] = left_last or right_last
    return entry


def _delta_to_session_entry(delta: Mapping[str, Any]) -> dict[str, Any]:
    """Build a clean session row from a pending delta without internal metadata."""
    delta_last = delta.get("last_activity_at")
    entry = _empty_session_entry()
    entry["requests"] = _coerce_int(delta.get("requests"))
    entry["tokens_saved"] = _coerce_int(delta.get("tokens_saved"))
    entry["compression_savings_usd"] = round(
        _coerce_signed_float(delta.get("compression_savings_usd")), 6
    )
    entry["total_input_tokens"] = _coerce_int(delta.get("total_input_tokens"))
    entry["total_input_cost_usd"] = round(_coerce_float(delta.get("total_input_cost_usd")), 6)
    delta_local = delta.get("local_input_tokens")
    entry["local_input_tokens"] = (
        None if delta_local is None or isinstance(delta_local, bool) else _coerce_int(delta_local)
    )
    entry["first_activity_at"] = delta.get("first_activity_at") or delta_last
    entry["last_activity_at"] = delta_last
    return entry


def _update_base_snapshot(
    delta: dict[str, Any],
    candidate: Mapping[str, Any],
) -> None:
    """Record or refresh a delta's contiguous persisted base without discarding a pre-prune snapshot."""
    cand_requests = _coerce_int(candidate.get("requests"))
    if cand_requests <= 0:
        return
    existing = delta.get("base_snapshot")
    if isinstance(existing, Mapping):
        existing_last_dt = _parse_timestamp(existing.get("last_activity_at"))
        candidate_first_dt = _parse_timestamp(candidate.get("first_activity_at"))
        if (
            existing_last_dt is not None
            and candidate_first_dt is not None
            and candidate_first_dt - existing_last_dt
            > timedelta(hours=DEFAULT_SESSION_INACTIVITY_HOURS)
        ):
            return
        if (cand_requests, candidate.get("last_activity_at") or "") < (
            _coerce_int(existing.get("requests")),
            existing.get("last_activity_at") or "",
        ):
            return
    delta["base_snapshot"] = dict(candidate)


def _collect_expired_merge_base(
    *maps: Mapping[str, dict[str, Any]],
    idle_cutoff_iso: str,
    merge_cutoff_iso: str,
) -> dict[str, dict[str, Any]]:
    """Collect expired candidate rows in [merge_cutoff_iso, idle_cutoff_iso), keeping the most complete per key."""
    combined: dict[str, dict[str, Any]] = {}
    for mapping in maps:
        if not isinstance(mapping, Mapping):
            continue
        for key, entry in mapping.items():
            last_activity = entry.get("last_activity_at")
            requests = _coerce_int(entry.get("requests"))
            if (
                not isinstance(last_activity, str)
                or requests <= 0
                or not (merge_cutoff_iso <= last_activity < idle_cutoff_iso)
            ):
                continue
            existing = combined.get(key)
            if existing is None or (requests, last_activity) > (
                _coerce_int(existing.get("requests")),
                existing.get("last_activity_at") or "",
            ):
                combined[key] = dict(entry)
    return combined


def _apply_expired_deltas_to_merge_state(
    merged_sessions: dict[str, dict[str, Any]],
    seed_merge_base: dict[str, dict[str, Any]],
    expired_deltas: Mapping[str, Mapping[str, Any]],
    *,
    idle_cutoff_iso: str,
    merge_cutoff_iso: str,
    window: timedelta,
) -> None:
    """Fold unsaved expired local deltas into contiguous active rows or the expired merge base."""
    for key, raw_delta in expired_deltas.items():
        entry = _delta_to_session_entry(raw_delta)
        exp_last = entry.get("last_activity_at")
        if (
            _coerce_int(entry.get("requests")) <= 0
            or not isinstance(exp_last, str)
            or not (merge_cutoff_iso <= exp_last < idle_cutoff_iso)
        ):
            continue
        exp_first_dt = _parse_timestamp(entry.get("first_activity_at") or exp_last)
        exp_last_dt = _parse_timestamp(exp_last)
        if exp_first_dt is None or exp_last_dt is None:
            continue
        active = merged_sessions.get(key)
        if active is not None:
            active_last = active.get("last_activity_at")
            if active_last is None:
                continue
            active_last_dt = _parse_timestamp(active_last)
            raw_active_first_dt = _parse_timestamp(active.get("first_activity_at"))
            active_first_dt = raw_active_first_dt or active_last_dt
            if (
                active_first_dt is not None
                and active_last_dt is not None
                and not (active_first_dt - exp_last_dt > window)
                and not (exp_first_dt - active_last_dt > window)
            ):
                combined = _combine_session_entries(active, entry)
                existing_mb = seed_merge_base.get(key)
                if (
                    isinstance(existing_mb, Mapping)
                    and raw_active_first_dt is not None
                    and _coerce_int(existing_mb.get("requests")) > 0
                ):
                    mb_last_dt = _parse_timestamp(existing_mb.get("last_activity_at"))
                    if (
                        mb_last_dt is not None
                        and raw_active_first_dt - mb_last_dt > window
                        and (exp_first_dt <= mb_last_dt or exp_first_dt - mb_last_dt <= window)
                    ):
                        combined = _combine_session_entries(existing_mb, combined)
                        seed_merge_base.pop(key, None)
                merged_sessions[key] = combined
                continue
        existing_mb = seed_merge_base.get(key)
        if existing_mb is None:
            seed_merge_base[key] = entry
            continue
        mb_last_dt = _parse_timestamp(existing_mb.get("last_activity_at"))
        mb_first_dt = _parse_timestamp(existing_mb.get("first_activity_at")) or mb_last_dt
        if mb_first_dt is None or mb_last_dt is None:
            seed_merge_base[key] = entry
        elif not (exp_first_dt - mb_last_dt > window) and not (mb_first_dt - exp_last_dt > window):
            seed_merge_base[key] = _combine_session_entries(existing_mb, entry)
        elif exp_last_dt > mb_last_dt:
            seed_merge_base[key] = entry


def _partition_sessions_for_persistence(
    sessions: Mapping[str, dict[str, Any]],
    existing_merge_base: Mapping[str, dict[str, Any]],
    *,
    reference_time: datetime,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Split sessions into active persisted rows and a bounded expired merge base."""
    idle_cutoff_iso = _to_utc_iso(
        reference_time - timedelta(hours=DEFAULT_SESSION_INACTIVITY_HOURS)
    )
    merge_cutoff_iso = _to_utc_iso(
        reference_time - timedelta(hours=DEFAULT_SESSION_MERGE_BASE_HOURS)
    )
    window = timedelta(hours=DEFAULT_SESSION_INACTIVITY_HOURS)
    active: dict[str, dict[str, Any]] = {}
    merge_base: dict[str, dict[str, Any]] = {}
    if isinstance(existing_merge_base, Mapping):
        for key, entry in existing_merge_base.items():
            last_activity = entry.get("last_activity_at")
            if (
                isinstance(last_activity, str)
                and _coerce_int(entry.get("requests")) > 0
                and merge_cutoff_iso <= last_activity < idle_cutoff_iso
            ):
                merge_base[key] = dict(entry)
    for key, entry in sessions.items():
        last_activity = entry.get("last_activity_at")
        if last_activity is None or last_activity >= idle_cutoff_iso:
            active[key] = dict(entry)
        elif (
            isinstance(last_activity, str)
            and _coerce_int(entry.get("requests")) > 0
            and last_activity >= merge_cutoff_iso
        ):
            existing = merge_base.get(key)
            if existing is None or (_coerce_int(entry.get("requests")), last_activity) > (
                _coerce_int(existing.get("requests")),
                existing.get("last_activity_at") or "",
            ):
                merge_base[key] = dict(entry)
    for key in list(merge_base):
        if key not in active:
            continue
        active_first_dt = _parse_timestamp(active[key].get("first_activity_at"))
        mb_last_dt = _parse_timestamp(merge_base[key].get("last_activity_at"))
        if not (
            active_first_dt is not None
            and mb_last_dt is not None
            and active_first_dt - mb_last_dt > window
        ):
            del merge_base[key]
    if len(active) > DEFAULT_MAX_SESSIONS:
        active = dict(
            sorted(
                active.items(),
                key=lambda item: item[1]["last_activity_at"] or "",
                reverse=True,
            )[:DEFAULT_MAX_SESSIONS]
        )
    if len(merge_base) > DEFAULT_MAX_SESSIONS:
        merge_base = dict(
            sorted(
                merge_base.items(),
                key=lambda item: item[1]["last_activity_at"] or "",
                reverse=True,
            )[:DEFAULT_MAX_SESSIONS]
        )
    return active, merge_base


def _select_contiguous_merge_base(
    delta: Mapping[str, Any],
    disk_mb: Mapping[str, Any] | None,
    *,
    merge_cutoff_iso: str,
    window: timedelta,
    active_base: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Return the contiguous merge base from disk or in-memory delta snapshot."""
    active_first_dt: datetime | None = None
    if active_base is not None:
        active_first_dt = _parse_timestamp(active_base.get("first_activity_at"))
        if active_first_dt is None:
            return None
    delta_first_dt = _parse_timestamp(
        delta.get("first_activity_at") or delta.get("last_activity_at")
    )

    def _is_eligible(candidate: Mapping[str, Any]) -> bool:
        if _coerce_int(candidate.get("requests")) <= 0:
            return False
        cand_last_dt = _parse_timestamp(candidate.get("last_activity_at"))
        if active_first_dt is not None and (
            cand_last_dt is None or active_first_dt - cand_last_dt <= window
        ):
            return False
        return (
            cand_last_dt is None
            or delta_first_dt is None
            or delta_first_dt <= cand_last_dt
            or delta_first_dt - cand_last_dt <= window
        )

    valid_disk: dict[str, Any] | None = None
    if (
        isinstance(disk_mb, Mapping)
        and isinstance(disk_mb.get("last_activity_at"), str)
        and disk_mb["last_activity_at"] >= merge_cutoff_iso
        and _is_eligible(disk_mb)
    ):
        valid_disk = dict(disk_mb)
    raw_delta_mb = delta.get("base_snapshot")
    valid_delta = (
        dict(raw_delta_mb)
        if isinstance(raw_delta_mb, Mapping) and _is_eligible(raw_delta_mb)
        else None
    )
    if valid_disk is None:
        return valid_delta
    if valid_delta is None:
        return valid_disk
    disk_first_dt = _parse_timestamp(valid_disk.get("first_activity_at"))
    delta_last_dt = _parse_timestamp(valid_delta.get("last_activity_at"))
    if (
        disk_first_dt is not None
        and delta_last_dt is not None
        and disk_first_dt - delta_last_dt > window
    ):
        return _combine_session_entries(valid_delta, valid_disk)
    delta_first_cand_dt = _parse_timestamp(valid_delta.get("first_activity_at"))
    disk_last_dt = _parse_timestamp(valid_disk.get("last_activity_at"))
    if (
        delta_first_cand_dt is not None
        and disk_last_dt is not None
        and delta_first_cand_dt - disk_last_dt > window
    ):
        return _combine_session_entries(valid_disk, valid_delta)
    disk_key = (_coerce_int(valid_disk.get("requests")), valid_disk.get("last_activity_at") or "")
    delta_key = (
        _coerce_int(valid_delta.get("requests")),
        valid_delta.get("last_activity_at") or "",
    )
    return valid_disk if disk_key >= delta_key else valid_delta


def _merge_session_deltas(
    base_sessions: Mapping[str, dict[str, Any]],
    deltas: Mapping[str, dict[str, Any]],
    *,
    reference_time: datetime,
    base_merge_base: Mapping[str, dict[str, Any]] | None = None,
    unmerged_expired_out: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Overlay unsaved per-session deltas onto a normalized disk snapshot."""
    idle_cutoff_iso = _to_utc_iso(
        reference_time - timedelta(hours=DEFAULT_SESSION_INACTIVITY_HOURS)
    )
    merge_cutoff_iso = _to_utc_iso(
        reference_time - timedelta(hours=DEFAULT_SESSION_MERGE_BASE_HOURS)
    )
    merged: dict[str, dict[str, Any]] = {}
    window = timedelta(hours=DEFAULT_SESSION_INACTIVITY_HOURS)

    def _record_unmerged_expired(key_name: str, dropped_delta: Mapping[str, Any]) -> None:
        if unmerged_expired_out is None:
            return
        entry = _delta_to_session_entry(dropped_delta)
        last_ts = entry.get("last_activity_at")
        if (
            _coerce_int(entry.get("requests")) > 0
            and isinstance(last_ts, str)
            and merge_cutoff_iso <= last_ts < idle_cutoff_iso
        ):
            unmerged_expired_out[key_name] = entry

    for key in dict.fromkeys([*base_sessions.keys(), *deltas.keys()]):
        base = base_sessions.get(key)
        delta = deltas.get(key)
        if base is not None and delta is not None:
            base_last = base.get("last_activity_at")
            delta_last = delta.get("last_activity_at")
            combined_last = (
                max(base_last, delta_last)
                if base_last is not None and delta_last is not None
                else (base_last if base_last is not None else delta_last)
            )
            if combined_last is not None and combined_last < idle_cutoff_iso:
                if base_last is not None:
                    base = None
                _record_unmerged_expired(key, delta)
                delta = None
            else:
                base_last_dt = _parse_timestamp(base_last)
                base_first_dt = _parse_timestamp(base.get("first_activity_at")) or base_last_dt
                if (
                    base_first_dt is not None
                    and base_last_dt is not None
                    and base_first_dt > base_last_dt
                ):
                    base_first_dt = base_last_dt
                delta_first_dt = _parse_timestamp(delta.get("first_activity_at") or delta_last)
                delta_last_dt = _parse_timestamp(delta_last)
                delta_bridged_dt = _parse_timestamp(delta.get("bridged_activity_at"))
                delta_bridge_end_dt = (
                    max(delta_last_dt, delta_bridged_dt)
                    if delta_last_dt is not None and delta_bridged_dt is not None
                    else (delta_last_dt or delta_bridged_dt)
                )
                if (
                    base_last_dt is not None
                    and delta_first_dt is not None
                    and base_last_dt < delta_first_dt
                ):
                    if delta_first_dt - base_last_dt > window:
                        base = None
                elif (
                    base_first_dt is not None
                    and delta_bridge_end_dt is not None
                    and delta_bridge_end_dt < base_first_dt
                ) and base_first_dt - delta_bridge_end_dt > window:
                    _record_unmerged_expired(key, delta)
                    delta = None
        if base is not None and delta is not None:
            combined = _combine_session_entries(base, delta)
            saved_base = _select_contiguous_merge_base(
                delta,
                base_merge_base.get(key) if base_merge_base is not None else None,
                merge_cutoff_iso=merge_cutoff_iso,
                window=window,
                active_base=base,
            )
            if saved_base is not None:
                combined = _combine_session_entries(saved_base, combined)
            merged[key] = combined
        elif base is not None:
            last_activity = base.get("last_activity_at")
            if last_activity is None or last_activity >= idle_cutoff_iso:
                merged[key] = dict(base)
        elif delta is not None:
            delta_last = delta.get("last_activity_at")
            if delta_last is not None and delta_last < idle_cutoff_iso:
                _record_unmerged_expired(key, delta)
                continue
            saved_base = _select_contiguous_merge_base(
                delta,
                base_merge_base.get(key) if base_merge_base is not None else None,
                merge_cutoff_iso=merge_cutoff_iso,
                window=window,
            )
            if saved_base is not None:
                merged[key] = _combine_session_entries(saved_base, delta)
                continue
            merged[key] = _delta_to_session_entry(delta)
    if len(merged) > DEFAULT_MAX_SESSIONS:
        kept = sorted(
            merged.items(),
            key=lambda item: item[1]["last_activity_at"] or "",
            reverse=True,
        )[:DEFAULT_MAX_SESSIONS]
        merged = dict(kept)
    return merged


def _validated_bridge_timestamp(
    delta: Mapping[str, Any],
    disk_row: Mapping[str, Any] | None,
    *,
    idle_cutoff_iso: str,
) -> str | None:
    """Return the sibling's active timestamp when it bridges a stale delta, else None."""
    if not isinstance(disk_row, Mapping):
        return None
    disk_last = disk_row.get("last_activity_at")
    if not isinstance(disk_last, str) or disk_last < idle_cutoff_iso:
        return None
    disk_last_dt = _parse_timestamp(disk_last)
    delta_last_dt = _parse_timestamp(delta.get("last_activity_at"))
    if disk_last_dt is None or delta_last_dt is None or delta_last_dt > disk_last_dt:
        return None
    disk_first_dt = _parse_timestamp(disk_row.get("first_activity_at")) or disk_last_dt
    if disk_first_dt > disk_last_dt:
        disk_first_dt = disk_last_dt
    bridged_dt = _parse_timestamp(delta.get("bridged_activity_at"))
    anchor_dt = (
        max(delta_last_dt, bridged_dt)
        if bridged_dt is not None and bridged_dt <= disk_last_dt
        else delta_last_dt
    )
    window = timedelta(hours=DEFAULT_SESSION_INACTIVITY_HOURS)
    if anchor_dt >= disk_first_dt or (disk_first_dt - anchor_dt) <= window:
        return disk_last
    return None


def _normalize_by_model(raw: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(raw, dict):
        return {}
    result: dict[str, dict[str, Any]] = {}
    for model_name, entry in raw.items():
        model = _normalize_model(model_name)
        if not isinstance(entry, dict):
            continue
        normalized = _empty_by_model_entry()
        normalized["requests"] = _coerce_int(entry.get("requests"))
        normalized["tokens_saved"] = _coerce_int(entry.get("tokens_saved"))
        # Absent in state files written before this field existed -> 0.
        normalized["tool_tokens_saved"] = _coerce_int(entry.get("tool_tokens_saved"))
        normalized["compression_savings_usd"] = round(
            _coerce_signed_float(entry.get("compression_savings_usd")), 6
        )
        normalized["total_input_tokens"] = _coerce_int(entry.get("total_input_tokens"))
        normalized["total_input_cost_usd"] = round(
            _coerce_float(entry.get("total_input_cost_usd")), 6
        )
        result[model] = normalized
    return result


def _normalize_display_session(entry: Any) -> dict[str, Any]:
    if not isinstance(entry, dict):
        return _empty_display_session()

    started_at = _parse_timestamp(entry.get("started_at"))
    last_activity_at = _parse_timestamp(entry.get("last_activity_at"))

    if started_at is None or last_activity_at is None or last_activity_at < started_at:
        return _empty_display_session()

    tokens_saved = _coerce_int(entry.get("tokens_saved"))
    total_input_tokens = _coerce_int(entry.get("total_input_tokens"))
    total_before = tokens_saved + total_input_tokens
    savings_percent = round(
        (tokens_saved / total_before * 100) if total_before > 0 else 0.0,
        2,
    )

    # Presence of the list column is what distinguishes a v6+ session from one
    # written before cache-aware pricing existed. A pre-v6 session's single
    # dollar figure WAS the list figure, so it seeds both columns exactly, and
    # the session is labelled `list` because its mix was never persisted and
    # cannot be recovered. Written out rather than inlined into the dict below:
    # a money path should not hinge on the reader parsing a nested ternary.
    is_pre_v6 = "compression_savings_list_usd" not in entry
    savings_usd = _coerce_signed_float(entry.get("compression_savings_usd"))
    if is_pre_v6:
        savings_list_usd = savings_usd
        savings_basis = BASIS_LIST
    else:
        savings_list_usd = _coerce_signed_float(entry.get("compression_savings_list_usd"))
        savings_basis = str(entry.get("savings_basis") or BASIS_UNKNOWN)

    return {
        "requests": _coerce_int(entry.get("requests")),
        "tokens_saved": tokens_saved,
        "compression_savings_usd": round(savings_usd, 6),
        "compression_savings_list_usd": round(savings_list_usd, 6),
        "savings_basis": savings_basis,
        "tool_tokens_saved": _coerce_int(entry.get("tool_tokens_saved")),
        "tool_schema_savings_usd": round(
            _coerce_float(entry.get("tool_schema_savings_usd")),
            6,
        ),
        "cache_read_tokens": _coerce_int(entry.get("cache_read_tokens")),
        "cache_savings_usd": round(
            _coerce_float(entry.get("cache_savings_usd")),
            6,
        ),
        "total_input_tokens": total_input_tokens,
        "total_input_cost_usd": round(
            _coerce_float(entry.get("total_input_cost_usd")),
            6,
        ),
        "savings_percent": savings_percent,
        "started_at": _to_utc_iso(started_at),
        "last_activity_at": _to_utc_iso(last_activity_at),
    }


class SavingsTracker:
    """Persist bounded proxy compression savings history."""

    def __init__(
        self,
        path: str | None = None,
        max_history_points: int = DEFAULT_MAX_HISTORY_POINTS,
        max_history_age_days: int = DEFAULT_MAX_HISTORY_AGE_DAYS,
        max_response_history_points: int = DEFAULT_MAX_RESPONSE_HISTORY_POINTS,
        display_session_inactivity_minutes: int = (DEFAULT_DISPLAY_SESSION_INACTIVITY_MINUTES),
        stateless: bool = False,
        save_flush_every: int = 1,
    ) -> None:
        # In stateless mode the tracker keeps live counters in memory but never
        # writes proxy_savings.json (honors HeadroomConfig.stateless, which
        # disables all filesystem writes for read-only / container deployments).
        self._stateless = stateless
        self._path = Path(path or get_default_savings_storage_path())
        self._max_history_points = max_history_points
        self._max_history_age_days = max_history_age_days
        self._max_response_history_points = max(
            _coerce_int(
                max_response_history_points,
                DEFAULT_MAX_RESPONSE_HISTORY_POINTS,
            ),
            1,
        )
        self._display_session_inactivity_minutes = max(
            _coerce_int(
                display_session_inactivity_minutes,
                DEFAULT_DISPLAY_SESSION_INACTIVITY_MINUTES,
            ),
            1,
        )
        # ponytail: per-record save throttle. Default 1 = persist every call
        # (the durable default that direct/CLI callers rely on). The async proxy
        # opts into a higher value so it doesn't json.dumps + fsync the whole
        # history on every request. Lossless because _save_locked always writes
        # the FULL state — a skipped save just means the next one is complete.
        self._save_flush_every = max(_coerce_int(save_flush_every, 1), 1)
        self._since_save = 0
        self._lock = threading.Lock()
        self._persistence_healthy = True
        self._persistence_error: str | None = None
        self._needs_schema_save = False
        self._pending_session_deltas: dict[str, dict[str, Any]] = {}
        self._pending_expired_deltas: dict[str, dict[str, Any]] = {}
        self._last_disk_stat: tuple[int, int, int, int] | None = None
        self._disk_sessions_cache: (
            tuple[
                tuple[int, int, int, int],
                dict[str, dict[str, Any]],
                dict[str, dict[str, Any]],
            ]
            | None
        ) = None
        self._state, loaded_stat = self._load_state()
        if not self._stateless:
            self._last_disk_stat = loaded_stat
        self._persistent_metrics = PersistentMetricsState(self._state.pop("lifetime_metrics", None))
        if self._needs_schema_save and not self._stateless:
            with self._lock:
                self._save_locked()
        # Negative-savings warning state. A deployment that loses money loses it
        # on most turns, not one, so warning per turn would bury the signal in
        # its own repetition. Accumulate instead and emit a summary no more than
        # once per NEGATIVE_SAVINGS_WARN_INTERVAL_S — except the first, which is
        # immediate, because the operator should learn on turn one rather than a
        # minute in.
        self._negative_savings_count = 0
        self._negative_savings_usd = 0.0
        self._negative_savings_last_warn: float | None = None

    @property
    def storage_path(self) -> str:
        return str(self._path)

    def _note_negative_savings(
        self,
        *,
        model: str | None,
        delta_usd: float,
        compression: float,
        tool_schema: float,
    ) -> None:
        """Warn that a request's measured savings came out negative.

        Negative savings mean the rewrite cost more than it removed on that turn
        — normally because it displaced tokens out of the cached prefix. It is
        not an accounting artifact and it is not self-correcting, so it warrants
        WARNING rather than a metric an operator has to go looking for.
        """

        self._negative_savings_count += 1
        self._negative_savings_usd += delta_usd
        now = _monotonic()
        last = self._negative_savings_last_warn
        if last is not None and (now - last) < NEGATIVE_SAVINGS_WARN_INTERVAL_S:
            return
        self._negative_savings_last_warn = now
        logger.warning(
            "event=savings_negative model=%s request_usd=%.6f compression_usd=%.6f "
            "tool_schema_usd=%.6f negative_requests=%d negative_usd_total=%.6f "
            "hint=%s",
            model or "unknown",
            delta_usd,
            compression,
            tool_schema,
            self._negative_savings_count,
            self._negative_savings_usd,
            "compression is costing more than it saves on this traffic; "
            "check prompt-cache busts in /stats prefix_cache.compression_vs_cache",
        )

    def record_compression_savings(
        self,
        *,
        model: str,
        tokens_saved: int,
        provider: str | None = None,
        agent: str | None = None,
        total_input_tokens: int | None = None,
        total_input_cost_usd: float | None = None,
        timestamp: datetime | str | None = None,
    ) -> bool:
        """Persist a cumulative savings checkpoint when compression changed totals."""
        delta_tokens = _coerce_int(tokens_saved)
        if delta_tokens <= 0:
            return False

        timestamp_dt = (
            _parse_timestamp(timestamp)
            if isinstance(timestamp, str)
            else timestamp.astimezone(timezone.utc)
            if isinstance(timestamp, datetime)
            else _utc_now()
        )
        if timestamp_dt is None:
            timestamp_dt = _utc_now()

        delta_usd = _estimate_compression_savings_usd(model, delta_tokens)

        with self._lock:
            lifetime = self._state["lifetime"]
            lifetime["tokens_saved"] += delta_tokens
            lifetime["compression_savings_usd"] = round(
                lifetime["compression_savings_usd"] + delta_usd, 6
            )
            lifetime["total_input_tokens"] = max(
                lifetime["total_input_tokens"],
                _coerce_int(total_input_tokens, default=lifetime["total_input_tokens"]),
            )
            lifetime["total_input_cost_usd"] = round(
                max(
                    lifetime["total_input_cost_usd"],
                    _coerce_float(
                        total_input_cost_usd,
                        default=lifetime["total_input_cost_usd"],
                    ),
                ),
                6,
            )

            self._record_by_model_locked(
                model,
                tokens_saved_delta=delta_tokens,
                savings_usd_delta=delta_usd,
            )

            self._state["history"].append(
                {
                    "timestamp": _to_utc_iso(timestamp_dt),
                    "provider": _normalize_provider(provider),
                    "agent": _normalize_agent(agent),
                    "model": _normalize_model(model)[:MAX_LABEL_LENGTH],
                    "total_tokens_saved": lifetime["tokens_saved"],
                    "compression_savings_usd": lifetime["compression_savings_usd"],
                    "total_input_tokens": lifetime["total_input_tokens"],
                    "total_input_cost_usd": lifetime["total_input_cost_usd"],
                }
            )
            self._trim_history_locked(reference_time=timestamp_dt)
            self._maybe_save_locked()
            return True

    def record_request(
        self,
        *,
        model: str,
        input_tokens: int,
        local_input_tokens: int | None = None,
        tokens_saved: int,
        # Tool-schema deferral for this request, DISJOINT from ``tokens_saved``
        # (which is the bare message figure). The caller has always had this
        # number and already folds it into the priced dollars below; it simply
        # had no parameter to arrive through, so per-model tokens stayed
        # message-only while per-model dollars did not.
        tool_search_saved: int = 0,
        output_tokens_saved: int = 0,
        # High end of a modelled output-savings range (benchmark factors give a
        # band, not a point); ``None`` means the saving is a point estimate and
        # the high end equals ``output_tokens_saved``. Lifetime-only.
        output_tokens_saved_high: int | None = None,
        # Tokens the model actually emitted, DISJOINT from
        # ``output_tokens_saved`` (which counts the ones it did not). Priced
        # into ``lifetime["total_output_cost_usd"]``; see the delta below.
        output_tokens: int = 0,
        provider: str | None = None,
        agent: str | None = None,
        project: str | None = None,
        # Harness session id (x-claude-code-session-id / x-headroom-session-id)
        # for per-session attribution. Named ``session_id`` because ``session``
        # is the display-session local below. Unattributed traffic (``None``)
        # skips the per-session map exactly like it skips the per-project one.
        session_id: str | None = None,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        uncached_input_tokens: int = 0,
        # True when the write count duplicates uncached input rather than a
        # separately billed provider bucket.
        cache_inferred: bool = False,
        total_input_tokens: int | None = None,
        total_input_cost_usd: float | None = None,
        # Mixed value types: per-layer dollars plus the string `basis` label
        # that says how soundly they were priced. See
        # ``estimate_request_savings_usd``, which produces it.
        estimated_savings_usd: Mapping[str, Any] | None = None,
        timestamp: datetime | str | None = None,
        # False for usage that belongs to a request already counted (a late
        # gateway usage relay): tokens and cost move, request counts do not.
        count_request: bool = True,
    ) -> bool:
        """Persist a canonical display-session update for every request."""
        n = int(count_request)
        timestamp_dt = (
            _parse_timestamp(timestamp)
            if isinstance(timestamp, str)
            else timestamp.astimezone(timezone.utc)
            if isinstance(timestamp, datetime)
            else _utc_now()
        )
        if timestamp_dt is None:
            timestamp_dt = _utc_now()

        delta_tokens_saved = _coerce_int(tokens_saved)
        delta_tool_tokens_saved = max(_coerce_int(tool_search_saved), 0)
        delta_input_tokens = _coerce_int(input_tokens)
        delta_local_input_tokens = (
            None if local_input_tokens is None else max(_coerce_int(local_input_tokens), 0)
        )
        delta_output_tokens_saved = max(_coerce_int(output_tokens_saved), 0)
        delta_output_tokens_saved_high = (
            delta_output_tokens_saved
            if output_tokens_saved_high is None
            else max(_coerce_int(output_tokens_saved_high), delta_output_tokens_saved)
        )
        delta_output_tokens = max(_coerce_int(output_tokens), 0)
        delta_cache_read_tokens = _coerce_int(cache_read_tokens)
        priced = estimated_savings_usd
        # ``estimate_request_savings_usd`` prices FOUR buckets, but this method
        # only ever read three — ``tool_schema`` was computed and dropped on the
        # floor. Tool-schema deferral is a quarter of the token headline on real
        # traffic (2.7M of 11.2M), and ``tokens_saved`` here is the bare
        # message-level figure (the caller folds deferral in separately for the
        # ledger, see prometheus_metrics.record_request), so the dollars were
        # simply missing rather than counted elsewhere. That is why "Cost saved"
        # read materially below the token-savings percent on the same traffic.
        # Add it to the compression bucket, matching how the PERF headline and
        # perf/analyzer fold deferral into one number.
        if priced is not None:
            # Two DISJOINT buckets: the caller passes bare message savings as
            # ``compression_tokens_saved`` and deferral separately as
            # ``tool_schema_tokens_saved`` (see prometheus_metrics.record_request),
            # so summing them is additive, not double counting. Written as a
            # statement rather than folded into the ternary below — a money path
            # should not depend on the reader knowing that ``a + b if c else d``
            # groups as ``(a + b) if c else d``.
            #
            # As of v6 these two arrive CACHE-AWARE and region-correct: the
            # compression bucket priced against the live zone (never a cache
            # read) and the tool-schema bucket against the prefix (on a warm
            # turn, entirely a cache read).
            #
            # These two are NOT floored at zero. A negative value here is a real
            # measurement, not an artifact: it says this turn's rewrite cost more
            # than it removed — the usual cause being that the rewrite moved
            # tokens out of the cached prefix (0.1x) and into the live zone,
            # where a cold Anthropic turn bills them at 1.25x list. Flooring that
            # at zero reported a gain on a turn that lost money, and the loss was
            # unrecoverable downstream because it was discarded here rather than
            # carried. The other two buckets below keep their floors: a provider
            # cache read is cheaper than a fresh read by construction, and output
            # shaping cannot lengthen the completion, so a negative there would
            # be an artifact rather than a loss.
            compression_usd = _coerce_signed_float(priced.get("compression"))
            tool_schema_usd = _coerce_signed_float(priced.get("tool_schema"))
            delta_savings_usd = compression_usd + tool_schema_usd
            delta_savings_list_usd = _coerce_signed_float(
                priced.get("compression_list")
            ) + _coerce_signed_float(priced.get("tool_schema_list"))
            delta_basis = priced.get("basis")
            if delta_savings_usd < 0:
                self._note_negative_savings(
                    model=model,
                    delta_usd=delta_savings_usd,
                    compression=compression_usd,
                    tool_schema=tool_schema_usd,
                )
        else:
            # No priced breakdown available: only message savings are known here,
            # so this path stays message-only exactly as before — and at list
            # price, which is what "no mix to price against" honestly means.
            delta_savings_usd = _estimate_compression_savings_usd(model, delta_tokens_saved)
            delta_savings_list_usd = delta_savings_usd
            delta_basis = BASIS_LIST if delta_tokens_saved > 0 else None
        delta_output_savings_usd = (
            max(_coerce_float(priced.get("output_shaping")), 0.0)
            if priced is not None
            else _estimate_output_savings_usd(model, delta_output_tokens_saved)
        )
        # Same per-token rate table that priced the low end.
        delta_output_savings_usd_high = _estimate_output_savings_usd(
            model, delta_output_tokens_saved_high
        )
        # Completion spend. ``total_input_cost_usd`` has never had an output
        # counterpart, so anything answering "what share of my bill did
        # Headroom remove" had to divide savings that include output shaping by
        # an input-only denominator, which overstates the rate. Estimated from
        # the same rate table as the output SAVINGS beside it, so the two are
        # consistent even when litellm has no price for the model.
        delta_output_cost_usd = _estimate_output_cost_usd(
            model,
            max(_coerce_int(output_tokens), 0),
        )
        delta_cache_savings_usd = (
            max(_coerce_float(priced.get("provider_cache")), 0.0)
            if priced is not None
            else _estimate_cache_savings_usd(model, delta_cache_read_tokens)
        )
        # The same figure that was just folded into ``delta_savings_usd``, kept
        # as its own delta so the layer is also recorded disjointly below. A
        # consumer can then recover message-only dollars by subtraction --
        # without this, checkpoint dollars (folded) over checkpoint tokens
        # (message-only) imply a $/token inflated by 1 + tool/message, which on
        # tool-heavy traffic (ratios of 5x+ observed) exceeds the model's own
        # input price. Without the priced breakdown nothing was folded either,
        # so 0.0 keeps the disjoint field consistent with the sum.
        delta_tool_savings_usd = (
            max(_coerce_float(priced.get("tool_schema")), 0.0) if priced is not None else 0.0
        )
        delta_input_cost_usd = _estimate_input_cost_usd(
            model,
            delta_input_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            uncached_input_tokens=uncached_input_tokens,
            cache_inferred=cache_inferred,
        )

        with self._lock:
            lifetime = self._state["lifetime"]
            previous_total_input_tokens = lifetime["total_input_tokens"]
            previous_total_input_cost_usd = lifetime["total_input_cost_usd"]

            next_total_input_tokens = max(
                previous_total_input_tokens + delta_input_tokens,
                _coerce_int(
                    total_input_tokens,
                    default=previous_total_input_tokens + delta_input_tokens,
                ),
            )
            next_total_input_cost_usd = round(
                max(
                    previous_total_input_cost_usd + delta_input_cost_usd,
                    _coerce_float(
                        total_input_cost_usd,
                        default=previous_total_input_cost_usd + delta_input_cost_usd,
                    ),
                ),
                6,
            )
            session_input_tokens_delta = max(
                next_total_input_tokens - previous_total_input_tokens,
                0,
            )
            session_input_cost_delta = round(
                max(next_total_input_cost_usd - previous_total_input_cost_usd, 0.0),
                6,
            )

            lifetime["requests"] += n
            lifetime["tokens_saved"] += delta_tokens_saved
            lifetime["compression_savings_usd"] = round(
                lifetime["compression_savings_usd"] + delta_savings_usd,
                6,
            )
            lifetime["compression_savings_list_usd"] = round(
                _coerce_signed_float(lifetime.get("compression_savings_list_usd"))
                + delta_savings_list_usd,
                6,
            )
            lifetime["savings_basis"] = _blend_basis(lifetime.get("savings_basis"), delta_basis)
            lifetime["cache_read_tokens"] += delta_cache_read_tokens
            lifetime["cache_savings_usd"] = round(
                lifetime["cache_savings_usd"] + delta_cache_savings_usd,
                6,
            )
            lifetime["total_input_tokens"] = next_total_input_tokens
            lifetime["total_input_cost_usd"] = next_total_input_cost_usd
            lifetime["output_tokens_saved"] = (
                lifetime.get("output_tokens_saved", 0) + delta_output_tokens_saved
            )
            lifetime["output_savings_usd"] = round(
                lifetime.get("output_savings_usd", 0.0) + delta_output_savings_usd,
                6,
            )
            # High end of the output-savings range; equals the low end for
            # point estimates. Both state builders always write these keys.
            lifetime["output_tokens_saved_high"] += delta_output_tokens_saved_high
            lifetime["output_savings_usd_high"] = round(
                lifetime["output_savings_usd_high"] + delta_output_savings_usd_high,
                6,
            )
            lifetime["tool_tokens_saved"] += delta_tool_tokens_saved
            lifetime["tool_schema_savings_usd"] = round(
                lifetime["tool_schema_savings_usd"] + delta_tool_savings_usd,
                6,
            )
            # Actual output tokens emitted (not saved): the cumulative the
            # history checkpoints need so a per-bucket output-reduction rate
            # (saved / (saved + actual)) can be diffed out of consecutive
            # checkpoints, exactly like cache_read_tokens. Lazy key, same
            # legacy-tolerant shape as output_tokens_saved above.
            lifetime["output_tokens"] = lifetime.get("output_tokens", 0) + delta_output_tokens
            lifetime["total_output_cost_usd"] = round(
                lifetime.get("total_output_cost_usd", 0.0) + delta_output_cost_usd,
                6,
            )

            session = self._state["display_session"]
            last_activity = _parse_timestamp(session.get("last_activity_at"))
            if last_activity is None or self._is_display_session_expired(
                last_activity,
                reference_time=timestamp_dt,
            ):
                session = _empty_display_session()
                session["started_at"] = _to_utc_iso(timestamp_dt)
                self._state["display_session"] = session

            session["requests"] += n
            session["tokens_saved"] += delta_tokens_saved
            session["compression_savings_usd"] = round(
                session["compression_savings_usd"] + delta_savings_usd,
                6,
            )
            session["compression_savings_list_usd"] = round(
                _coerce_signed_float(session.get("compression_savings_list_usd"))
                + delta_savings_list_usd,
                6,
            )
            session["savings_basis"] = _blend_basis(session.get("savings_basis"), delta_basis)
            session["tool_tokens_saved"] += delta_tool_tokens_saved
            session["tool_schema_savings_usd"] = round(
                session["tool_schema_savings_usd"] + delta_tool_savings_usd,
                6,
            )
            session["cache_read_tokens"] += delta_cache_read_tokens
            session["cache_savings_usd"] = round(
                session["cache_savings_usd"] + delta_cache_savings_usd,
                6,
            )
            session["total_input_tokens"] += session_input_tokens_delta
            session["total_input_cost_usd"] = round(
                session["total_input_cost_usd"] + session_input_cost_delta,
                6,
            )
            total_before = session["tokens_saved"] + session["total_input_tokens"]
            session["savings_percent"] = round(
                (session["tokens_saved"] / total_before * 100) if total_before > 0 else 0.0,
                2,
            )
            session["last_activity_at"] = _to_utc_iso(timestamp_dt)
            if session.get("started_at") is None:
                session["started_at"] = session["last_activity_at"]

            self._record_by_model_locked(
                model,
                requests_delta=n,
                tokens_saved_delta=delta_tokens_saved,
                tool_tokens_saved_delta=delta_tool_tokens_saved,
                savings_usd_delta=delta_savings_usd,
                input_tokens_delta=delta_input_tokens,
                input_cost_usd_delta=delta_input_cost_usd,
            )

            self._record_project_locked(
                project,
                timestamp_dt=timestamp_dt,
                requests_delta=n,
                tokens_saved_delta=delta_tokens_saved,
                savings_usd_delta=delta_savings_usd,
                input_tokens_delta=delta_input_tokens,
                input_cost_usd_delta=delta_input_cost_usd,
            )

            self._record_session_locked(
                session_id,
                timestamp_dt=timestamp_dt,
                requests_delta=n,
                tokens_saved_delta=delta_tokens_saved + delta_tool_tokens_saved,
                savings_usd_delta=delta_savings_usd,
                input_tokens_delta=delta_input_tokens,
                input_cost_usd_delta=delta_input_cost_usd,
                local_input_tokens_delta=delta_local_input_tokens,
            )

            # In --mode cache, headroom's own compression (tokens_saved) is
            # near-always 0 by design — the frozen prefix is byte-replayed,
            # not lossy-compressed, to keep Bedrock's prompt cache warm. Gating
            # on tokens_saved alone silently dropped every history point on
            # those requests even though real cache-read savings occurred.
            # Append whenever any savings mechanism produced a saving. Actual
            # output activity must also emit: consumers derive per-bucket
            # output-reduction rates by diffing consecutive checkpoints, so an
            # output-only request that only bumped lifetime["output_tokens"]
            # would otherwise be invisible to the window it lands in and
            # overstate the reduction rate.
            if (
                delta_tokens_saved > 0
                or delta_cache_read_tokens > 0
                or delta_output_tokens_saved > 0
                or delta_tool_tokens_saved > 0
                or delta_output_tokens > 0
            ):
                self._state["history"].append(
                    {
                        "timestamp": _to_utc_iso(timestamp_dt),
                        "provider": _normalize_provider(provider),
                        "agent": _normalize_agent(agent),
                        "model": _normalize_model(model)[:MAX_LABEL_LENGTH],
                        "total_tokens_saved": lifetime["tokens_saved"],
                        "compression_savings_usd": lifetime["compression_savings_usd"],
                        "cache_read_tokens": lifetime["cache_read_tokens"],
                        "cache_savings_usd": lifetime["cache_savings_usd"],
                        "total_input_tokens": lifetime["total_input_tokens"],
                        "total_input_cost_usd": lifetime["total_input_cost_usd"],
                        "output_tokens_saved": lifetime.get("output_tokens_saved", 0),
                        "output_tokens": lifetime.get("output_tokens", 0),
                        "output_savings_usd": lifetime.get("output_savings_usd", 0.0),
                        "tool_tokens_saved": lifetime["tool_tokens_saved"],
                        "tool_schema_savings_usd": lifetime["tool_schema_savings_usd"],
                        "total_output_cost_usd": lifetime.get("total_output_cost_usd", 0.0),
                    }
                )
                self._trim_history_locked(reference_time=timestamp_dt)

            self._maybe_save_locked()
            return True

    def record_lifetime_request(self, *, persist: bool = True, **metrics: Any) -> None:
        """Record one completed request in the durable Lifetime aggregate."""

        model = _normalize_model(metrics.get("model"))
        input_tokens = _coerce_int(metrics.get("input_tokens"))
        cache_read_tokens = _coerce_int(metrics.get("cache_read_tokens"))
        cache_write_tokens = _coerce_int(metrics.get("cache_write_tokens"))
        uncached_input_tokens = _coerce_int(metrics.get("uncached_input_tokens"))
        # POPPED, not read: `metrics` is forwarded verbatim to
        # `PersistentMetricsState.record_request`, whose signature is an
        # explicit keyword list with no **kwargs. `cache_inferred` is a pricing
        # input (it tells the counterfactual to drop a write bucket the
        # provider never billed), not a metric that aggregate stores, so it
        # must not survive into that call.
        cache_inferred = bool(metrics.pop("cache_inferred", False))
        metrics.setdefault(
            "input_usd",
            _estimate_input_cost_usd(
                model,
                input_tokens,
                cache_read_tokens=cache_read_tokens,
                cache_write_tokens=cache_write_tokens,
                uncached_input_tokens=uncached_input_tokens,
                cache_inferred=cache_inferred,
            ),
        )
        # Cache-aware, like every other savings figure as of v6. ``tokens_saved``
        # here is message compression, so it prices against the LIVE ZONE — the
        # region handlers actually compress, and the one region that can never
        # have been a cache read. The caller (prometheus_metrics.record_request)
        # already hands us the full breakdown, so no new plumbing is needed;
        # a caller that omits it degrades to list price and says so.
        if "compression_savings_usd" not in metrics:
            priced = estimate_request_savings_usd(
                model,
                compression_tokens_saved=_coerce_int(metrics.get("tokens_saved")),
                output_tokens=_coerce_int(metrics.get("output_tokens")),
                cache_read_tokens=cache_read_tokens,
                cache_write_tokens=cache_write_tokens,
                cache_write_5m_tokens=_coerce_int(metrics.get("cache_write_5m_tokens")),
                cache_write_1h_tokens=_coerce_int(metrics.get("cache_write_1h_tokens")),
                uncached_input_tokens=uncached_input_tokens,
                cache_inferred=cache_inferred,
                local_input_tokens=input_tokens,
                provider=metrics.get("provider"),
            )
            metrics["compression_savings_usd"] = priced["compression"]
            metrics["compression_savings_list_usd"] = priced["compression_list"]
            metrics["savings_basis"] = priced["basis"]
        metrics.setdefault(
            "cache_savings_usd", _estimate_cache_savings_usd(model, cache_read_tokens)
        )
        with self._lock:
            self._persistent_metrics.record_request(**metrics)
            if persist:
                self._maybe_save_locked()

    def record_lifetime_stack(self, stack: str | None) -> None:
        """Mirror the existing inbound stack dimension without another save."""

        with self._lock:
            self._persistent_metrics.record_stack(stack)

    def record_lifetime_failed(
        self, *, provider: str | None = None, model: str | None = None
    ) -> None:
        """Record a failed proxy request without changing legacy history."""

        with self._lock:
            self._persistent_metrics.record_failed(provider=provider, model=model)
            self._maybe_save_locked()

    def record_lifetime_rate_limited(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
        source: str = "headroom",
    ) -> None:
        """Record a rate-limited proxy request without changing legacy history.

        ``source`` distinguishes Headroom's own limiter from an upstream 429 —
        see ``PrometheusMetrics.record_rate_limited``.
        """

        with self._lock:
            self._persistent_metrics.record_rate_limited(
                provider=provider, model=model, source=source
            )
            self._maybe_save_locked()

    def record_lifetime_cache_bust(self, *, tokens_lost: int) -> None:
        with self._lock:
            self._persistent_metrics.record_cache_bust(tokens_lost=tokens_lost)
            self._maybe_save_locked()

    def record_lifetime_cache_miss(self, *, provider: str | None, reason: str | None) -> None:
        with self._lock:
            self._persistent_metrics.record_cache_miss(provider=provider, reason=reason)
            self._maybe_save_locked()

    def _record_project_locked(
        self,
        project: str | None,
        *,
        timestamp_dt: datetime,
        requests_delta: int = 0,
        tokens_saved_delta: int = 0,
        savings_usd_delta: float = 0.0,
        input_tokens_delta: int = 0,
        input_cost_usd_delta: float = 0.0,
    ) -> None:
        """Accumulate per-project savings. Caller must hold ``self._lock``.

        Unattributed traffic (``project`` missing or unusable) is skipped so
        existing aggregate behavior is unchanged. The map is capped at
        ``DEFAULT_MAX_PROJECTS`` entries, evicting the smallest/oldest bucket.
        """
        name = sanitize_project_name(project)
        if name is None:
            return
        projects: dict[str, dict[str, Any]] = self._state.setdefault("projects", {})
        entry = projects.setdefault(name, _empty_project_entry())
        entry["requests"] += max(requests_delta, 0)
        entry["tokens_saved"] += max(tokens_saved_delta, 0)
        entry["compression_savings_usd"] = round(
            entry["compression_savings_usd"] + savings_usd_delta, 6
        )
        entry["total_input_tokens"] += max(input_tokens_delta, 0)
        entry["total_input_cost_usd"] = round(
            entry["total_input_cost_usd"] + max(input_cost_usd_delta, 0.0), 6
        )
        entry["last_activity_at"] = _to_utc_iso(timestamp_dt)
        if len(projects) > DEFAULT_MAX_PROJECTS:
            evict = min(
                (key for key in projects if key != name),
                key=lambda key: (
                    projects[key]["tokens_saved"],
                    projects[key]["last_activity_at"] or "",
                ),
            )
            del projects[evict]

    def _archive_pending_expired_delta_locked(
        self,
        key: str,
        delta: Mapping[str, Any],
        *,
        merge_cutoff_iso: str,
    ) -> None:
        """Retain an unsaved expired local delta in memory until the next durable merge."""
        entry = _delta_to_session_entry(delta)
        last_ts = entry.get("last_activity_at")
        if (
            _coerce_int(entry.get("requests")) <= 0
            or not isinstance(last_ts, str)
            or last_ts < merge_cutoff_iso
        ):
            return
        prev = self._pending_expired_deltas.get(key)
        if prev is None:
            self._pending_expired_deltas[key] = entry
            return
        prev_first_dt = _parse_timestamp(
            prev.get("first_activity_at") or prev.get("last_activity_at")
        )
        prev_last_dt = _parse_timestamp(prev.get("last_activity_at"))
        entry_first_dt = _parse_timestamp(entry.get("first_activity_at") or last_ts)
        entry_last_dt = _parse_timestamp(last_ts)
        window = timedelta(hours=DEFAULT_SESSION_INACTIVITY_HOURS)
        if (
            prev_first_dt is not None
            and prev_last_dt is not None
            and entry_first_dt is not None
            and entry_last_dt is not None
            and not (entry_first_dt - prev_last_dt > window)
            and not (prev_first_dt - entry_last_dt > window)
        ):
            self._pending_expired_deltas[key] = _combine_session_entries(prev, entry)
        elif last_ts > (prev.get("last_activity_at") or ""):
            self._pending_expired_deltas[key] = entry

    def _prune_pending_expired_deltas_locked(self, *, merge_cutoff_iso: str) -> None:
        """Bound in-memory expired deltas by age and session cardinality."""
        kept = {
            key: entry
            for key, entry in self._pending_expired_deltas.items()
            if isinstance(entry.get("last_activity_at"), str)
            and entry["last_activity_at"] >= merge_cutoff_iso
        }
        if len(kept) > DEFAULT_MAX_SESSIONS:
            kept = dict(
                sorted(
                    kept.items(),
                    key=lambda item: item[1]["last_activity_at"] or "",
                    reverse=True,
                )[:DEFAULT_MAX_SESSIONS]
            )
        self._pending_expired_deltas = kept

    def _record_session_locked(
        self,
        session_id: str | None,
        *,
        timestamp_dt: datetime,
        requests_delta: int = 0,
        tokens_saved_delta: int = 0,
        savings_usd_delta: float = 0.0,
        input_tokens_delta: int = 0,
        input_cost_usd_delta: float = 0.0,
        local_input_tokens_delta: int | None = None,
    ) -> None:
        """Accumulate per-session savings. Caller must hold ``self._lock``.

        Mirrors ``_record_project_locked`` on the same record path so global,
        per-project and per-session numbers cannot drift apart. Unattributed
        traffic (``session_id`` missing or unusable) is skipped. The map is
        bounded two ways; see DEFAULT_MAX_SESSIONS and
        DEFAULT_SESSION_INACTIVITY_HOURS at module scope.
        """
        key = sanitize_session_id(session_id)
        if key is None:
            return
        sessions: dict[str, dict[str, Any]] = self._state.setdefault("sessions", {})
        # Idle sweep against the incoming record's timestamp (matching
        # _trim_history_locked), never the wall clock. Entries without a
        # timestamp cannot be proven idle, so they stay until stamped or
        # evicted by the recency cap, matching _normalize_sessions.
        idle_cutoff_iso = _to_utc_iso(
            timestamp_dt - timedelta(hours=DEFAULT_SESSION_INACTIVITY_HOURS)
        )
        merge_cutoff_iso = _to_utc_iso(
            timestamp_dt - timedelta(hours=DEFAULT_SESSION_MERGE_BASE_HOURS)
        )
        pre_sweep_raw = sessions.get(key)
        pre_sweep_entry = dict(pre_sweep_raw) if isinstance(pre_sweep_raw, dict) else None
        bridged_keys: set[str] = set()
        disk_stat: tuple[int, int, int, int] | None = None
        disk_sessions: dict[str, dict[str, Any]] | None = None
        disk_merge_base: dict[str, dict[str, Any]] | None = None
        if not self._stateless:
            stale_pending_keys = [
                existing_key
                for existing_key, delta in self._pending_session_deltas.items()
                if delta.get("last_activity_at") is not None
                and delta["last_activity_at"] < idle_cutoff_iso
            ]
            if stale_pending_keys:
                disk_stat = _stat_token(self._path)
                if disk_stat is not None and disk_stat != self._last_disk_stat:
                    disk_data = self._read_disk_sessions_locked(disk_stat)
                    if disk_data is None:
                        # Unreadable sibling snapshot: defer pruning until the next read or flush.
                        bridged_keys.update(stale_pending_keys)
                    else:
                        disk_sessions, disk_merge_base = disk_data
                        for existing_key in stale_pending_keys:
                            delta = self._pending_session_deltas[existing_key]
                            disk_row = disk_sessions.get(existing_key)
                            bridged_ts = _validated_bridge_timestamp(
                                delta,
                                disk_row,
                                idle_cutoff_iso=idle_cutoff_iso,
                            )
                            if bridged_ts is not None:
                                prev_bridged = delta.get("bridged_activity_at")
                                if prev_bridged is None or bridged_ts > prev_bridged:
                                    delta["bridged_activity_at"] = bridged_ts
                                if isinstance(disk_row, dict):
                                    _update_base_snapshot(delta, disk_row)
                                bridged_keys.add(existing_key)
                            else:
                                stale_delta = self._pending_session_deltas.pop(existing_key)
                                self._archive_pending_expired_delta_locked(
                                    existing_key,
                                    stale_delta,
                                    merge_cutoff_iso=merge_cutoff_iso,
                                )
                else:
                    for existing_key in stale_pending_keys:
                        stale_delta = self._pending_session_deltas.pop(existing_key)
                        self._archive_pending_expired_delta_locked(
                            existing_key,
                            stale_delta,
                            merge_cutoff_iso=merge_cutoff_iso,
                        )
            if self._pending_expired_deltas:
                self._prune_pending_expired_deltas_locked(merge_cutoff_iso=merge_cutoff_iso)
        idle_keys = [
            existing_key
            for existing_key, entry in sessions.items()
            if existing_key not in bridged_keys
            and entry["last_activity_at"] is not None
            and entry["last_activity_at"] < idle_cutoff_iso
        ]
        if not self._stateless and idle_keys and disk_stat is None:
            disk_stat = _stat_token(self._path)
        for idle_key in idle_keys:
            expired = sessions.pop(idle_key)
            if (
                not self._stateless
                and disk_stat == self._last_disk_stat
                and _coerce_int(expired.get("requests")) > 0
                and expired["last_activity_at"] >= merge_cutoff_iso
            ):
                merge_base = self._state.setdefault("session_merge_base", {})
                existing_mb = merge_base.get(idle_key)
                if existing_mb is None or (
                    _coerce_int(expired.get("requests")),
                    expired["last_activity_at"],
                ) > (
                    _coerce_int(existing_mb.get("requests")),
                    existing_mb.get("last_activity_at") or "",
                ):
                    merge_base[idle_key] = dict(expired)
        if not self._stateless:
            merge_base = self._state.get("session_merge_base")
            if isinstance(merge_base, dict) and merge_base:
                kept_mb = {
                    mb_key: mb_entry
                    for mb_key, mb_entry in merge_base.items()
                    if isinstance(mb_entry.get("last_activity_at"), str)
                    and mb_entry["last_activity_at"] >= merge_cutoff_iso
                }
                if len(kept_mb) > DEFAULT_MAX_SESSIONS:
                    kept_mb = dict(
                        sorted(
                            kept_mb.items(),
                            key=lambda item: item[1]["last_activity_at"] or "",
                            reverse=True,
                        )[:DEFAULT_MAX_SESSIONS]
                    )
                self._state["session_merge_base"] = kept_mb
        is_new = key not in sessions or sessions[key]["requests"] == 0
        entry = sessions.setdefault(key, _empty_session_entry())
        entry["requests"] += max(requests_delta, 0)
        entry["tokens_saved"] += max(tokens_saved_delta, 0)
        entry["compression_savings_usd"] = round(
            entry["compression_savings_usd"] + savings_usd_delta, 6
        )
        entry["total_input_tokens"] += max(input_tokens_delta, 0)
        entry["total_input_cost_usd"] = round(
            entry["total_input_cost_usd"] + max(input_cost_usd_delta, 0.0), 6
        )
        if is_new:
            entry["local_input_tokens"] = local_input_tokens_delta
        elif entry.get("local_input_tokens") is not None and local_input_tokens_delta is not None:
            entry["local_input_tokens"] += local_input_tokens_delta
        else:
            entry["local_input_tokens"] = None
        iso_ts = _to_utc_iso(timestamp_dt)
        prev_first_entry = entry.get("first_activity_at")
        if is_new or prev_first_entry is None or iso_ts < prev_first_entry:
            entry["first_activity_at"] = iso_ts
        prev_last_entry = entry.get("last_activity_at")
        if is_new or prev_last_entry is None or iso_ts > prev_last_entry:
            entry["last_activity_at"] = iso_ts
        if not self._stateless:
            pending = self._pending_session_deltas.get(key)
            prior_saved: dict[str, Any] | None = None
            if disk_stat is None:
                disk_stat = _stat_token(self._path)
            if disk_stat is not None:
                if disk_stat != self._last_disk_stat:
                    if disk_sessions is None:
                        disk_data = self._read_disk_sessions_locked(disk_stat)
                        if disk_data is not None:
                            disk_sessions, disk_merge_base = disk_data
                    if disk_sessions is not None:
                        prior_saved = disk_sessions.get(key) or (
                            disk_merge_base.get(key) if disk_merge_base is not None else None
                        )
                    elif pending is None:
                        prior_saved = pre_sweep_entry or self._state.get(
                            "session_merge_base", {}
                        ).get(key)
                elif pending is None:
                    prior_saved = pre_sweep_entry or self._state.get("session_merge_base", {}).get(
                        key
                    )
            if pending is None:
                new_pending: dict[str, Any] = {
                    "requests": max(requests_delta, 0),
                    "tokens_saved": max(tokens_saved_delta, 0),
                    "compression_savings_usd": round(savings_usd_delta, 6),
                    "total_input_tokens": max(input_tokens_delta, 0),
                    "total_input_cost_usd": round(max(input_cost_usd_delta, 0.0), 6),
                    "local_input_tokens": local_input_tokens_delta,
                    "first_activity_at": iso_ts,
                    "last_activity_at": iso_ts,
                }
                if prior_saved is not None:
                    prior_last = prior_saved.get("last_activity_at")
                    if prior_last is None or prior_last >= idle_cutoff_iso:
                        _update_base_snapshot(new_pending, prior_saved)
                self._pending_session_deltas[key] = new_pending
            else:
                pending["requests"] += max(requests_delta, 0)
                pending["tokens_saved"] += max(tokens_saved_delta, 0)
                pending["compression_savings_usd"] = round(
                    pending["compression_savings_usd"] + savings_usd_delta, 6
                )
                pending["total_input_tokens"] += max(input_tokens_delta, 0)
                pending["total_input_cost_usd"] = round(
                    pending["total_input_cost_usd"] + max(input_cost_usd_delta, 0.0), 6
                )
                if (
                    pending.get("local_input_tokens") is not None
                    and local_input_tokens_delta is not None
                ):
                    pending["local_input_tokens"] += local_input_tokens_delta
                else:
                    pending["local_input_tokens"] = None
                prev_first = pending.get("first_activity_at")
                if prev_first is None or iso_ts < prev_first:
                    pending["first_activity_at"] = iso_ts
                prev_ts = pending.get("last_activity_at")
                if prev_ts is None or iso_ts > prev_ts:
                    pending["last_activity_at"] = iso_ts
                if disk_merge_base is not None:
                    disk_mb_row = disk_merge_base.get(key)
                    if isinstance(disk_mb_row, Mapping):
                        pending_first_dt = _parse_timestamp(pending.get("first_activity_at"))
                        mb_last_dt = _parse_timestamp(disk_mb_row.get("last_activity_at"))
                        if (
                            pending_first_dt is None
                            or mb_last_dt is None
                            or pending_first_dt <= mb_last_dt
                            or pending_first_dt - mb_last_dt
                            <= timedelta(hours=DEFAULT_SESSION_INACTIVITY_HOURS)
                        ):
                            _update_base_snapshot(pending, disk_mb_row)
                if prior_saved is not None:
                    prior_last = prior_saved.get("last_activity_at")
                    if (
                        prior_last is None
                        or prior_last >= idle_cutoff_iso
                        or _validated_bridge_timestamp(
                            pending, prior_saved, idle_cutoff_iso=idle_cutoff_iso
                        )
                        is not None
                    ):
                        _update_base_snapshot(pending, prior_saved)
        while len(sessions) > DEFAULT_MAX_SESSIONS:
            # Evict the least recently active session (unstamped entries sort oldest so they remain bounded by the cap).
            evict = min(
                (other for other in sessions if other != key),
                key=lambda other: sessions[other]["last_activity_at"] or "",
            )
            del sessions[evict]
        if not self._stateless:
            while len(self._pending_session_deltas) > DEFAULT_MAX_SESSIONS:
                # Prefer evicting deltas already dropped from sessions so pending state stays bounded and aligned across deferred or failed saves.
                evict_pending = min(
                    (other for other in self._pending_session_deltas if other != key),
                    key=lambda other: (
                        other in sessions,
                        self._pending_session_deltas[other].get("bridged_activity_at")
                        or self._pending_session_deltas[other].get("last_activity_at")
                        or "",
                    ),
                )
                del self._pending_session_deltas[evict_pending]

    def _record_by_model_locked(
        self,
        model: str,
        *,
        requests_delta: int = 0,
        tokens_saved_delta: int = 0,
        tool_tokens_saved_delta: int = 0,
        savings_usd_delta: float = 0.0,
        input_tokens_delta: int = 0,
        input_cost_usd_delta: float = 0.0,
    ) -> None:
        """Accumulate per-model savings. Caller must hold ``self._lock``.

        Lazy-inits ``by_model`` so existing state files without the key work
        without migration.
        """
        by_model: dict[str, dict[str, Any]] = self._state.setdefault("by_model", {})
        key = bounded_model_key(_normalize_model(model), by_model)
        entry = by_model.setdefault(key, _empty_by_model_entry())
        entry["requests"] += max(requests_delta, 0)
        entry["tokens_saved"] += max(tokens_saved_delta, 0)
        entry["tool_tokens_saved"] += max(tool_tokens_saved_delta, 0)
        entry["compression_savings_usd"] = round(
            entry["compression_savings_usd"] + savings_usd_delta, 6
        )
        entry["total_input_tokens"] += max(input_tokens_delta, 0)
        entry["total_input_cost_usd"] = round(
            entry["total_input_cost_usd"] + max(input_cost_usd_delta, 0.0), 6
        )

    def _projects_snapshot_locked(self) -> dict[str, dict[str, Any]]:
        """Per-project stats with a derived ``savings_percent``, sorted by savings."""
        projects = self._state.get("projects", {})
        ranked = sorted(
            projects.items(),
            key=lambda item: item[1]["tokens_saved"],
            reverse=True,
        )
        result: dict[str, dict[str, Any]] = {}
        for name, entry in ranked:
            view = dict(entry)
            total_before = entry["tokens_saved"] + entry["total_input_tokens"]
            view["savings_percent"] = round(
                (entry["tokens_saved"] / total_before * 100) if total_before > 0 else 0.0,
                2,
            )
            result[name] = view
        return result

    def _read_disk_sessions_locked(
        self,
        current_stat: tuple[int, int, int, int],
    ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]] | None:
        """Read and cache normalized disk sessions and merge base for a newer file stat token."""
        if self._disk_sessions_cache is not None and self._disk_sessions_cache[0] == current_stat:
            return self._disk_sessions_cache[1], self._disk_sessions_cache[2]
        try:
            with open(self._path, encoding="utf-8") as handle:
                loaded_stat = _stat_token_from_stat(os.fstat(handle.fileno()))
                disk_raw = json.load(handle)
            if not isinstance(disk_raw, dict):
                return None
            disk_sessions = _normalize_sessions(disk_raw.get("sessions"), expire_idle=False)
            disk_merge_base = _normalize_sessions(
                disk_raw.get("session_merge_base"), expire_idle=False
            )
        except (OSError, json.JSONDecodeError):
            return None
        self._disk_sessions_cache = (loaded_stat, disk_sessions, disk_merge_base)
        return disk_sessions, disk_merge_base

    def _effective_sessions_locked(self) -> dict[str, dict[str, Any]]:
        """Return sessions merged with any newer snapshot written by another worker."""
        raw_local = self._state.get("sessions")
        local_sessions: dict[str, dict[str, Any]] = raw_local if isinstance(raw_local, dict) else {}
        if not self._stateless:
            current_stat = _stat_token(self._path)
            if current_stat is not None and current_stat != self._last_disk_stat:
                disk_data = self._read_disk_sessions_locked(current_stat)
                if disk_data is not None:
                    disk_sessions, disk_merge_base = disk_data
                    candidates = [
                        parsed
                        for src in (disk_sessions, self._pending_session_deltas)
                        for item in src.values()
                        if (parsed := _parse_timestamp(item.get("last_activity_at"))) is not None
                    ]
                    reference_time = max([_utc_now(), *candidates])
                    merged = _merge_session_deltas(
                        disk_sessions,
                        self._pending_session_deltas,
                        reference_time=reference_time,
                        base_merge_base=disk_merge_base,
                    )
                    if self._pending_expired_deltas:
                        idle_cutoff_iso = _to_utc_iso(
                            reference_time - timedelta(hours=DEFAULT_SESSION_INACTIVITY_HOURS)
                        )
                        merge_cutoff_iso = _to_utc_iso(
                            reference_time - timedelta(hours=DEFAULT_SESSION_MERGE_BASE_HOURS)
                        )
                        live_merge_base = _collect_expired_merge_base(
                            disk_merge_base,
                            disk_sessions,
                            idle_cutoff_iso=idle_cutoff_iso,
                            merge_cutoff_iso=merge_cutoff_iso,
                        )
                        _apply_expired_deltas_to_merge_state(
                            merged,
                            live_merge_base,
                            self._pending_expired_deltas,
                            idle_cutoff_iso=idle_cutoff_iso,
                            merge_cutoff_iso=merge_cutoff_iso,
                            window=timedelta(hours=DEFAULT_SESSION_INACTIVITY_HOURS),
                        )
                    return merged
        candidates = [
            parsed
            for item in local_sessions.values()
            if (parsed := _parse_timestamp(item.get("last_activity_at"))) is not None
        ]
        reference_time = max([_utc_now(), *candidates])
        return _prune_idle_sessions(local_sessions, reference_time=reference_time)

    def _sessions_snapshot_locked(self) -> dict[str, dict[str, Any]]:
        """Per-session stats, same base fields as projects plus ``savings_percent_basis``."""
        sessions = self._effective_sessions_locked()
        ranked = sorted(
            sessions.items(),
            key=lambda item: item[1]["tokens_saved"],
            reverse=True,
        )
        return {session_id: _session_view(entry) for session_id, entry in ranked}

    def session_response(self, session_id: str) -> dict[str, Any] | None:
        """One session's stats row for ``GET /stats/sessions/<id>``.

        Returns the same view as a ``_sessions_snapshot_locked`` row, or
        ``None`` when the session id is unknown or unusable.
        """
        key = sanitize_session_id(session_id)
        if key is None:
            return None
        with self._lock:
            entry = self._effective_sessions_locked().get(key)
            if not isinstance(entry, dict):
                return None
            return _session_view(entry)

    def _by_model_snapshot_locked(self) -> dict[str, dict[str, Any]]:
        """Per-model stats ranked by savings."""
        by_model = self._state.get("by_model", {})
        ranked = sorted(
            by_model.items(),
            key=lambda item: item[1]["tokens_saved"] + item[1].get("tool_tokens_saved", 0),
            reverse=True,
        )
        result: dict[str, dict[str, Any]] = {}
        for model, entry in ranked:
            view = dict(entry)
            tool_saved = _coerce_int(entry.get("tool_tokens_saved"))
            # Deferred tool schemas never reached the model, so they were never in
            # ``total_input_tokens`` — the pre-Headroom denominator is the input we
            # sent plus what we withheld. Same construction the PERF headline and
            # perf/analyzer use, so a row and the total printed above it share one
            # definition of "saved".
            headline_saved = entry["tokens_saved"] + tool_saved
            total_before = headline_saved + entry["total_input_tokens"]
            # Named "headline" rather than "total" because this module already uses
            # ``total_tokens_saved`` for the cumulative lifetime figure on history
            # points; reusing it here would mean two different things in one file.
            view["headline_tokens_saved"] = headline_saved
            view["savings_percent"] = round(
                (headline_saved / total_before * 100) if total_before > 0 else 0.0,
                2,
            )
            result[model] = view
        return result

    def lifetime_totals(self) -> dict[str, Any]:
        """The persisted lifetime counters alone, without history or projects."""
        with self._lock:
            return dict(self._state["lifetime"])

    @property
    def persisted(self) -> bool:
        """Whether the totals survive a restart (False in stateless mode)."""
        return not self._stateless

    def lifetime_response(self) -> dict[str, Any]:
        """Return the durable aggregate used only by ``/stats-lifetime``."""

        with self._lock:
            response = self._persistent_metrics.snapshot(
                persistence={
                    "enabled": not self._stateless,
                    "healthy": self._persistence_healthy,
                    "error": (
                        "Lifetime metrics unavailable in stateless mode"
                        if self._stateless
                        else self._persistence_error
                    ),
                    "pending_records": 0 if self._stateless else self._since_save,
                }
            )
            response["projects"] = self._projects_snapshot_locked()
            response["sessions"] = self._sessions_snapshot_locked()
            return response

    def stats_preview(self, recent_points: int = 20, model: str = "") -> dict[str, Any]:
        """Return a compact preview for `/stats`."""
        snapshot = self.snapshot()
        tokens_saved = _coerce_int(snapshot["lifetime"].get("tokens_saved"))
        co2_mg = estimate_co2_saved_mg(tokens_saved, model=model)
        return {
            "schema_version": snapshot["schema_version"],
            "storage_path": snapshot["storage_path"],
            "lifetime": snapshot["lifetime"],
            "display_session": snapshot["display_session"],
            "display_session_policy": snapshot["display_session_policy"],
            "history_points": len(snapshot["history"]),
            "recent_history": snapshot["history"][-recent_points:],
            "retention": snapshot["retention"],
            "projects": snapshot["projects"],
            "projects_limit": DEFAULT_MAX_PROJECTS,
            "by_model": snapshot["by_model"],
            "co2": {
                "tokens_saved": tokens_saved,
                "co2_saved_mg": round(co2_mg, 3),
                "co2_saved_g": round(co2_mg / 1000, 6),
                "methodology": "EcoLogits v0.8 energy model x IEA 2023 global carbon intensity (0.4 kg CO2/kWh)",
                "note": "Conservative estimate. Actual savings vary by provider data center region.",
            },
        }

    def history_response(self, history_mode: str = "compact") -> dict[str, Any]:
        """Return frontend-friendly historical data for `/stats-history`."""
        snapshot = self.snapshot()
        raw_history = snapshot["history"]
        series = {
            "hourly": self._build_rollup(raw_history, bucket="hour"),
            "daily": self._build_rollup(raw_history, bucket="day"),
            "weekly": self._build_rollup(raw_history, bucket="week"),
            "monthly": self._build_rollup(raw_history, bucket="month"),
        }
        history = self._history_for_response(raw_history, mode=history_mode)
        return {
            "schema_version": snapshot["schema_version"],
            "generated_at": _to_utc_iso(_utc_now()),
            "storage_path": snapshot["storage_path"],
            "lifetime": snapshot["lifetime"],
            "display_session": snapshot["display_session"],
            "display_session_policy": snapshot["display_session_policy"],
            "history": history,
            "series": series,
            "exports": {
                "default_format": "json",
                "available_formats": ["json", "csv"],
                "available_series": ["history", *series.keys()],
            },
            "retention": snapshot["retention"],
            "projects": snapshot["projects"],
            "by_model": snapshot["by_model"],
            "history_summary": {
                "mode": history_mode,
                "stored_points": len(raw_history),
                "returned_points": len(history),
                "compacted": len(history) < len(raw_history),
            },
        }

    def export_rows(self, series: str = "history") -> list[dict[str, Any]]:
        """Return export rows for history or a rollup series."""
        response = self.history_response()
        if series == "history":
            return [dict(item) for item in response["history"]]
        return [dict(item) for item in response["series"].get(series, [])]

    def export_csv(self, series: str = "history") -> str:
        """Export history or rollup series as CSV."""
        rows = self.export_rows(series=series)
        if series == "history":
            fieldnames = [
                "timestamp",
                "total_tokens_saved",
                "compression_savings_usd",
                "total_input_tokens",
                "total_input_cost_usd",
            ]
        else:
            fieldnames = [
                "timestamp",
                "tokens_saved",
                "compression_savings_usd_delta",
                "total_tokens_saved",
                "compression_savings_usd",
                "total_input_tokens_delta",
                "total_input_tokens",
                "total_input_cost_usd_delta",
                "total_input_cost_usd",
                "output_tokens_saved_delta",
                "output_savings_usd_delta",
                "tool_tokens_saved_delta",
                "tool_schema_savings_usd_delta",
                "total_output_cost_usd_delta",
            ]

        buffer = StringIO()
        writer = DictWriter(buffer, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})
        return buffer.getvalue()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            history = [dict(item) for item in self._state["history"]]
            return {
                "schema_version": SCHEMA_VERSION,
                "storage_path": str(self._path),
                "lifetime": dict(self._state["lifetime"]),
                "display_session": self._display_session_snapshot_locked(),
                "display_session_policy": {
                    "rollover_inactivity_minutes": (self._display_session_inactivity_minutes),
                },
                "history": history,
                "retention": {
                    "max_history_points": self._max_history_points,
                    "max_history_age_days": self._max_history_age_days,
                    "max_response_history_points": self._max_response_history_points,
                },
                "projects": self._projects_snapshot_locked(),
                "by_model": self._by_model_snapshot_locked(),
            }

    def _default_state(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "lifetime": {
                "requests": 0,
                "tokens_saved": 0,
                "compression_savings_usd": 0.0,
                "compression_savings_list_usd": 0.0,
                "savings_basis": BASIS_UNKNOWN,
                "tool_tokens_saved": 0,
                "tool_schema_savings_usd": 0.0,
                "cache_read_tokens": 0,
                "cache_savings_usd": 0.0,
                "total_input_tokens": 0,
                "total_input_cost_usd": 0.0,
                "output_tokens_saved": 0,
                "output_savings_usd": 0.0,
                "output_tokens_saved_high": 0,
                "output_savings_usd_high": 0.0,
                "output_tokens": 0,
                "total_output_cost_usd": 0.0,
            },
            "display_session": _empty_display_session(),
            "history": [],
            "projects": {},
            "sessions": {},
            "session_merge_base": {},
            "by_model": {},
        }

    def _load_state(self) -> tuple[dict[str, Any], tuple[int, int, int, int] | None]:
        try:
            with open(self._path, encoding="utf-8") as f:
                loaded_stat = _stat_token_from_stat(os.fstat(f.fileno()))
                raw = json.load(f)
        except FileNotFoundError:
            return self._default_state(), None
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Failed to load savings history from %s: %s", self._path, e)
            self._persistence_healthy = False
            self._persistence_error = str(e)
            self._preserve_corrupt_file()
            return self._default_state(), None

        if not isinstance(raw, dict):
            self._persistence_healthy = False
            self._persistence_error = "Savings state root must be a JSON object"
            self._preserve_corrupt_file()
            return self._default_state(), None
        if _coerce_int(raw.get("schema_version")) != SCHEMA_VERSION:
            self._needs_schema_save = True
        return self._sanitize_state(raw), loaded_stat

    def _preserve_corrupt_file(self) -> None:
        """Best-effort retention of unreadable state before starting fresh."""

        timestamp = _to_utc_iso(_utc_now()).replace(":", "-")
        corrupt_path = self._path.with_name(f"{self._path.name}.corrupt-{timestamp}")
        try:
            self._path.replace(corrupt_path)
        except OSError:
            logger.warning("Could not preserve corrupt savings history at %s", self._path)

    def _sanitize_state(self, raw: Any) -> dict[str, Any]:
        if not isinstance(raw, dict):
            return self._default_state()

        history_raw = raw.get("history", [])
        normalized_history = []
        if isinstance(history_raw, list):
            for item in history_raw:
                normalized = _normalize_history_entry(item)
                if normalized is not None:
                    normalized_history.append(normalized)

        normalized_history.sort(key=lambda item: item["timestamp"])

        lifetime_raw = raw.get("lifetime", {})
        lifetime_requests = 0
        lifetime_tokens_saved = 0
        lifetime_savings_usd = 0.0
        lifetime_tool_tokens_saved = 0
        lifetime_tool_savings_usd = 0.0
        lifetime_cache_read_tokens = 0
        lifetime_cache_savings_usd = 0.0
        lifetime_input_tokens = 0
        lifetime_input_cost_usd = 0.0
        lifetime_savings_list_usd = 0.0
        lifetime_basis = BASIS_UNKNOWN
        migrated_at = None
        is_v6_lifetime = False
        lifetime_output_tokens_saved = 0
        lifetime_output_savings_usd = 0.0
        lifetime_output_tokens_saved_high: int | None = None
        lifetime_output_savings_usd_high: float | None = None
        lifetime_output_tokens = 0
        lifetime_output_cost_usd = 0.0
        if isinstance(lifetime_raw, dict):
            lifetime_requests = _coerce_int(lifetime_raw.get("requests"))
            lifetime_tokens_saved = _coerce_int(lifetime_raw.get("tokens_saved"))
            lifetime_savings_usd = _coerce_signed_float(lifetime_raw.get("compression_savings_usd"))
            lifetime_tool_tokens_saved = _coerce_int(lifetime_raw.get("tool_tokens_saved"))
            lifetime_tool_savings_usd = _coerce_float(lifetime_raw.get("tool_schema_savings_usd"))
            lifetime_cache_read_tokens = _coerce_int(lifetime_raw.get("cache_read_tokens"))
            lifetime_cache_savings_usd = _coerce_float(lifetime_raw.get("cache_savings_usd"))
            lifetime_input_tokens = _coerce_int(lifetime_raw.get("total_input_tokens"))
            lifetime_input_cost_usd = _coerce_float(lifetime_raw.get("total_input_cost_usd"))
            migrated_at = lifetime_raw.get("savings_basis_migrated_at")
            is_v6_lifetime = "compression_savings_list_usd" in lifetime_raw
            if is_v6_lifetime:
                lifetime_savings_list_usd = _coerce_signed_float(
                    lifetime_raw.get("compression_savings_list_usd")
                )
                lifetime_basis = str(lifetime_raw.get("savings_basis") or BASIS_UNKNOWN)
            lifetime_output_tokens_saved = _coerce_int(lifetime_raw.get("output_tokens_saved"))
            lifetime_output_savings_usd = _coerce_float(lifetime_raw.get("output_savings_usd"))
            if "output_tokens_saved_high" in lifetime_raw:
                lifetime_output_tokens_saved_high = _coerce_int(
                    lifetime_raw.get("output_tokens_saved_high")
                )
            if "output_savings_usd_high" in lifetime_raw:
                lifetime_output_savings_usd_high = _coerce_float(
                    lifetime_raw.get("output_savings_usd_high")
                )
            lifetime_output_tokens = _coerce_int(lifetime_raw.get("output_tokens"))
            lifetime_output_cost_usd = _coerce_float(lifetime_raw.get("total_output_cost_usd"))

        if normalized_history:
            last = normalized_history[-1]
            # A losing request that saves no tokens and reads no cache appends
            # no checkpoint, so the saved total can legitimately sit BELOW the
            # last checkpoint. Only trust the checkpoint for dollars when the
            # saved counters show the lifetime block is behind it.
            history_ahead = (
                lifetime_tokens_saved < last["total_tokens_saved"]
                or lifetime_cache_read_tokens < _coerce_int(last.get("cache_read_tokens"))
                or lifetime_output_tokens_saved < _coerce_int(last.get("output_tokens_saved"))
                or lifetime_tool_tokens_saved < _coerce_int(last.get("tool_tokens_saved"))
                or not (
                    isinstance(lifetime_raw, dict) and "compression_savings_usd" in lifetime_raw
                )
            )
            lifetime_tokens_saved = max(
                lifetime_tokens_saved,
                last["total_tokens_saved"],
            )
            if history_ahead:
                # The checkpoint is the newer source here; a numeric max() would
                # discard a newer negative total in favour of an older higher one.
                lifetime_savings_usd = _coerce_signed_float(last["compression_savings_usd"])
            lifetime_tool_tokens_saved = max(
                lifetime_tool_tokens_saved,
                _coerce_int(last.get("tool_tokens_saved")),
            )
            lifetime_tool_savings_usd = max(
                lifetime_tool_savings_usd,
                _coerce_float(last.get("tool_schema_savings_usd")),
            )
            lifetime_input_tokens = max(
                lifetime_input_tokens,
                _coerce_int(last.get("total_input_tokens")),
            )
            lifetime_input_cost_usd = max(
                lifetime_input_cost_usd,
                _coerce_float(last.get("total_input_cost_usd")),
            )
            # The output side accumulates the same way and is checkpointed the
            # same way, so it recovers the same way. Without this a restart
            # restarted the counters at 0 while history kept the old totals,
            # and the rollup's max(delta, 0) then swallowed the difference.
            lifetime_output_tokens_saved = max(
                lifetime_output_tokens_saved,
                _coerce_int(last.get("output_tokens_saved")),
            )
            lifetime_output_savings_usd = max(
                lifetime_output_savings_usd,
                _coerce_float(last.get("output_savings_usd")),
            )
            lifetime_output_tokens = max(
                lifetime_output_tokens,
                _coerce_int(last.get("output_tokens")),
            )
            lifetime_output_cost_usd = max(
                lifetime_output_cost_usd,
                _coerce_float(last.get("total_output_cost_usd")),
            )

        # v6 migration seed. Runs HERE, after the history back-fill above, not
        # beside the lifetime read: a state whose `lifetime` block is missing or
        # empty still recovers its totals from the last history point, and
        # seeding before that ran left the list column at 0 while the effective
        # column carried the recovered dollars — a total that reads as a 100%
        # cache-aware saving on data that was entirely list-priced.
        #
        # Everything a pre-v6 install accumulated was flat list price, so it
        # seeds BOTH columns: for that history they genuinely are the same
        # number. The cache mix that would let us re-derive the honest value was
        # never persisted — which is the whole reason v6 exists — so the total
        # stays labelled `list` for the life of the install, and
        # `savings_basis_migrated_at` marks where the honest numbers begin.
        if not is_v6_lifetime and (lifetime_requests or lifetime_savings_usd):
            lifetime_savings_list_usd = lifetime_savings_usd
            lifetime_basis = BASIS_LIST
            if not migrated_at:
                migrated_at = _to_utc_iso(_utc_now())
                self._needs_schema_save = True

        raw_sessions = _normalize_sessions(raw.get("sessions"), expire_idle=False)
        raw_merge_base = _normalize_sessions(raw.get("session_merge_base"), expire_idle=False)
        startup_candidates = [
            parsed
            for src in (raw_sessions, raw_merge_base)
            for item in src.values()
            if (parsed := _parse_timestamp(item.get("last_activity_at"))) is not None
        ]
        startup_ref = max([_utc_now(), *startup_candidates])
        active_sessions, merge_base = _partition_sessions_for_persistence(
            raw_sessions,
            raw_merge_base,
            reference_time=startup_ref,
        )
        state = {
            "schema_version": SCHEMA_VERSION,
            "lifetime": {
                "requests": lifetime_requests,
                "tokens_saved": lifetime_tokens_saved,
                "compression_savings_usd": round(lifetime_savings_usd, 6),
                "compression_savings_list_usd": round(lifetime_savings_list_usd, 6),
                "savings_basis": lifetime_basis,
                "savings_basis_migrated_at": migrated_at,
                "tool_tokens_saved": lifetime_tool_tokens_saved,
                "tool_schema_savings_usd": round(lifetime_tool_savings_usd, 6),
                "cache_read_tokens": lifetime_cache_read_tokens,
                "cache_savings_usd": round(lifetime_cache_savings_usd, 6),
                "total_input_tokens": lifetime_input_tokens,
                "total_input_cost_usd": round(lifetime_input_cost_usd, 6),
                "output_tokens_saved": lifetime_output_tokens_saved,
                "output_savings_usd": round(lifetime_output_savings_usd, 6),
                # A high end below the low end can only come from the history repair above raising the low end; never let the band invert.
                "output_tokens_saved_high": max(
                    lifetime_output_tokens_saved_high or 0, lifetime_output_tokens_saved
                ),
                "output_savings_usd_high": round(
                    max(lifetime_output_savings_usd_high or 0.0, lifetime_output_savings_usd), 6
                ),
                "output_tokens": lifetime_output_tokens,
                "total_output_cost_usd": round(lifetime_output_cost_usd, 6),
            },
            "display_session": _normalize_display_session(raw.get("display_session")),
            "history": normalized_history,
            "projects": _normalize_projects(raw.get("projects")),
            "sessions": active_sessions,
            "session_merge_base": merge_base,
            "by_model": _normalize_by_model(raw.get("by_model")),
        }
        raw_lifetime_metrics = raw.get("lifetime_metrics")
        if isinstance(raw_lifetime_metrics, dict):
            state["lifetime_metrics"] = raw_lifetime_metrics
        else:
            state["lifetime_metrics"] = self._migrate_v4_lifetime_metrics(state)
            self._needs_schema_save = True

        if normalized_history:
            reference_time = _parse_timestamp(normalized_history[-1]["timestamp"]) or _utc_now()
            original_state = self._state if hasattr(self, "_state") else None
            self._state = state
            try:
                self._trim_history_locked(reference_time=reference_time)
                state = self._state
            finally:
                if original_state is not None:
                    self._state = original_state

        return state

    def _migrate_v4_lifetime_metrics(self, state: dict[str, Any]) -> dict[str, Any]:
        """Seed the v5 aggregate from the best information available in v4."""

        history = state["history"]
        display_session = state["display_session"]
        started_at = (
            history[0]["timestamp"]
            if history
            else display_session.get("started_at") or _to_utc_iso(_utc_now())
        )
        last_activity_at = (
            history[-1]["timestamp"] if history else display_session.get("last_activity_at")
        )
        legacy = state["lifetime"]
        return {
            "started_at": started_at,
            "last_activity_at": last_activity_at,
            "full_fidelity_started_at": _to_utc_iso(_utc_now()),
            "requests": {"total": legacy["requests"]},
            "tokens": {
                "input": legacy["total_input_tokens"],
                "attempted_input": legacy["total_input_tokens"] + legacy["tokens_saved"],
                "saved": legacy["tokens_saved"],
            },
            "prefix_cache": {"cache_read_tokens": legacy["cache_read_tokens"]},
            "cost": {
                "input_usd": legacy["total_input_cost_usd"],
                "compression_savings_usd": legacy["compression_savings_usd"],
                "cache_savings_usd": legacy["cache_savings_usd"],
            },
            "models": {
                "tracked": {},
                "other": {
                    "requests": legacy["requests"],
                    "input_tokens": legacy["total_input_tokens"],
                    "attempted_input_tokens": legacy["total_input_tokens"] + legacy["tokens_saved"],
                    "tokens_saved": legacy["tokens_saved"],
                    "last_activity_at": last_activity_at,
                },
            },
        }

    def _trim_history_locked(self, reference_time: datetime | None = None) -> None:
        history = self._state["history"]
        if not history:
            return

        if self._max_history_age_days > 0:
            cutoff = (reference_time or _utc_now()) - timedelta(days=self._max_history_age_days)
            filtered = [
                item
                for item in history
                if (_parse_timestamp(item["timestamp"]) or _utc_now()) >= cutoff
            ]
            if not filtered:
                filtered = [history[-1]]
            history = filtered

        if self._max_history_points > 0 and len(history) > self._max_history_points:
            history = history[-self._max_history_points :]

        self._state["history"] = history

    def _history_for_response(
        self,
        history: list[dict[str, Any]],
        *,
        mode: str,
    ) -> list[dict[str, Any]]:
        if mode == "none":
            return []
        if mode == "full":
            return [dict(item) for item in history]
        return self._compact_history(history)

    def _compact_history(self, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(history) <= self._max_response_history_points:
            return [dict(item) for item in history]

        # Keep the recent tail dense for charts while evenly sampling older
        # checkpoints so long-running installs don't return unbounded payloads.
        recent_points = min(
            max(self._max_response_history_points // 3, 50),
            self._max_response_history_points - 1,
        )
        recent = history[-recent_points:]
        older = history[:-recent_points]
        older_slots = self._max_response_history_points - len(recent)
        if older_slots <= 0 or not older:
            return [dict(item) for item in recent[-self._max_response_history_points :]]

        if older_slots == 1:
            sampled_older = [older[0]]
        else:
            sampled_older = [
                older[((len(older) - 1) * index) // (older_slots - 1)]
                for index in range(older_slots)
            ]

        compacted: list[dict[str, Any]] = []
        seen_timestamps: set[str] = set()
        for point in [*sampled_older, *recent]:
            timestamp = point.get("timestamp")
            if not isinstance(timestamp, str) or timestamp in seen_timestamps:
                continue
            seen_timestamps.add(timestamp)
            compacted.append(dict(point))

        return compacted

    def flush(self) -> None:
        """Persist any records held back by the save throttle.

        Call on graceful shutdown so a batched proxy doesn't drop the tail of
        recent requests. No-op when nothing is buffered.
        """
        with self._lock:
            if self._since_save > 0 or self._needs_schema_save:
                self._save_locked()

    def _maybe_save_locked(self) -> None:
        """Throttled persist: write only every ``_save_flush_every`` records.

        Caller must hold ``self._lock``. Lossless by design — see ``__init__``.
        """
        self._since_save += 1
        if self._since_save >= self._save_flush_every:
            self._save_locked()

    def _save_locked(self) -> None:
        if self._stateless:
            # Stateless mode: live counters stay in memory; nothing is persisted.
            self._since_save = 0
            self._needs_schema_save = False
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = self._path.with_name(f".{self._path.name}.lock")
            with _exclusive_file_lock(lock_path):
                sessions_to_write: dict[str, dict[str, Any]] | None = None
                merge_base_to_write: dict[str, dict[str, Any]] = {}
                # Any read or parse failure other than "no file yet" must abort the save:
                # writing without the sibling snapshot would erase its sessions.
                # The outer handler keeps pending deltas for the next attempt.
                try:
                    current_stat = _stat_token_from_stat(self._path.stat())
                except FileNotFoundError:
                    current_stat = None
                if current_stat is not None and current_stat != self._last_disk_stat:
                    try:
                        with open(self._path, encoding="utf-8") as handle:
                            disk_raw = json.load(handle)
                        if isinstance(disk_raw, dict):
                            disk_sessions = _normalize_sessions(
                                disk_raw.get("sessions"), expire_idle=False
                            )
                            disk_merge_base = _normalize_sessions(
                                disk_raw.get("session_merge_base"), expire_idle=False
                            )
                            candidates = [
                                parsed
                                for src in (disk_sessions, self._pending_session_deltas)
                                for item in src.values()
                                if (parsed := _parse_timestamp(item.get("last_activity_at")))
                                is not None
                            ]
                            ref_time = max([_utc_now(), *candidates])
                            unmerged_expired: dict[str, dict[str, Any]] = {}
                            merged_sessions = _merge_session_deltas(
                                disk_sessions,
                                self._pending_session_deltas,
                                reference_time=ref_time,
                                base_merge_base=disk_merge_base,
                                unmerged_expired_out=unmerged_expired,
                            )
                            idle_cutoff_iso = _to_utc_iso(
                                ref_time - timedelta(hours=DEFAULT_SESSION_INACTIVITY_HOURS)
                            )
                            merge_cutoff_iso = _to_utc_iso(
                                ref_time - timedelta(hours=DEFAULT_SESSION_MERGE_BASE_HOURS)
                            )
                            seed_merge_base = _collect_expired_merge_base(
                                disk_merge_base,
                                disk_sessions,
                                idle_cutoff_iso=idle_cutoff_iso,
                                merge_cutoff_iso=merge_cutoff_iso,
                            )
                            window = timedelta(hours=DEFAULT_SESSION_INACTIVITY_HOURS)
                            if self._pending_expired_deltas:
                                _apply_expired_deltas_to_merge_state(
                                    merged_sessions,
                                    seed_merge_base,
                                    self._pending_expired_deltas,
                                    idle_cutoff_iso=idle_cutoff_iso,
                                    merge_cutoff_iso=merge_cutoff_iso,
                                    window=window,
                                )
                            if unmerged_expired:
                                _apply_expired_deltas_to_merge_state(
                                    merged_sessions,
                                    seed_merge_base,
                                    unmerged_expired,
                                    idle_cutoff_iso=idle_cutoff_iso,
                                    merge_cutoff_iso=merge_cutoff_iso,
                                    window=window,
                                )
                            sessions_to_write, merge_base_to_write = (
                                _partition_sessions_for_persistence(
                                    merged_sessions,
                                    seed_merge_base,
                                    reference_time=ref_time,
                                )
                            )
                    except ValueError as e:
                        raise OSError(f"Unreadable savings snapshot: {e}") from e
                    if sessions_to_write is None:
                        raise OSError("Savings state root must be a JSON object")
                if sessions_to_write is None:
                    local_sessions = self._state.get("sessions", {})
                    candidates = [
                        parsed
                        for item in local_sessions.values()
                        if (parsed := _parse_timestamp(item.get("last_activity_at"))) is not None
                    ]
                    ref_time = max([_utc_now(), *candidates])
                    sessions_to_write, merge_base_to_write = _partition_sessions_for_persistence(
                        local_sessions,
                        self._state.get("session_merge_base", {}),
                        reference_time=ref_time,
                    )

                saved_at = _to_utc_iso(_utc_now())
                lifetime_metrics = self._persistent_metrics.to_dict()
                lifetime_metrics["persistence"]["last_saved_at"] = saved_at
                payload = {
                    "schema_version": SCHEMA_VERSION,
                    "lifetime": self._state["lifetime"],
                    "display_session": self._state["display_session"],
                    "history": self._state["history"],
                    "projects": self._state.get("projects", {}),
                    "sessions": sessions_to_write,
                    "by_model": self._state.get("by_model", {}),
                    "lifetime_metrics": lifetime_metrics,
                }
                if merge_base_to_write:
                    payload["session_merge_base"] = merge_base_to_write
                json_data = json.dumps(payload, separators=(",", ":"))

                fd, tmp_path = tempfile.mkstemp(
                    dir=self._path.parent,
                    prefix=".proxy_savings_",
                    suffix=".tmp",
                )
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as f:
                        f.write(json_data)
                        f.flush()
                        os.fsync(f.fileno())
                        written_stat = _stat_token_from_stat(os.fstat(f.fileno()))
                    Path(tmp_path).replace(self._path)
                except Exception:
                    try:
                        Path(tmp_path).unlink()
                    except OSError:
                        pass
                    raise

                # Persist the rename itself: the fsync above flushed the file's bytes, but the directory entry needs a directory fsync (POSIX).
                try:
                    dir_fd = os.open(self._path.parent, os.O_RDONLY)
                    try:
                        os.fsync(dir_fd)
                    finally:
                        os.close(dir_fd)
                except OSError:
                    pass

                # Reset only after a durable write. A failed save leaves the counter and pending deltas untouched so the next record retries.
                self._state["sessions"] = sessions_to_write
                self._state["session_merge_base"] = merge_base_to_write
                self._pending_session_deltas.clear()
                self._pending_expired_deltas.clear()
                self._last_disk_stat = written_stat
                self._disk_sessions_cache = None
                self._persistent_metrics.set_last_saved_at(saved_at)
                self._persistence_healthy = True
                self._persistence_error = None
                self._needs_schema_save = False
                self._since_save = 0
        except OSError as e:
            logger.warning("Failed to save savings history to %s: %s", self._path, e)
            self._persistence_healthy = False
            self._persistence_error = str(e)

    def _display_session_snapshot_locked(
        self,
        reference_time: datetime | None = None,
    ) -> dict[str, Any]:
        session = dict(self._state["display_session"])
        last_activity = _parse_timestamp(session.get("last_activity_at"))
        if last_activity is None or self._is_display_session_expired(
            last_activity,
            reference_time=reference_time,
        ):
            return _empty_display_session()

        total_before = _coerce_int(session.get("tokens_saved")) + _coerce_int(
            session.get("total_input_tokens")
        )
        session["savings_percent"] = round(
            (_coerce_int(session.get("tokens_saved")) / total_before * 100)
            if total_before > 0
            else 0.0,
            2,
        )
        session["compression_savings_usd"] = round(
            _coerce_signed_float(session.get("compression_savings_usd")),
            6,
        )
        session["total_input_cost_usd"] = round(
            _coerce_float(session.get("total_input_cost_usd")),
            6,
        )
        return session

    def _is_display_session_expired(
        self,
        last_activity: datetime,
        *,
        reference_time: datetime | None = None,
    ) -> bool:
        return (reference_time or _utc_now()) - last_activity > timedelta(
            minutes=self._display_session_inactivity_minutes
        )

    def _build_rollup(
        self,
        history: list[dict[str, Any]],
        bucket: str,
    ) -> list[dict[str, Any]]:
        if not history:
            return []

        aggregated: dict[str, dict[str, Any]] = {}
        prev_total_tokens = 0
        prev_total_usd = 0.0
        prev_total_input_tokens = 0
        prev_total_input_cost_usd = 0.0
        prev_output_tokens = 0
        prev_output_usd = 0.0
        prev_tool_tokens = 0
        prev_tool_usd = 0.0
        prev_output_cost_usd = 0.0
        prev_cache_read_tokens = 0
        prev_cache_savings_usd = 0.0
        # What the bucket's cache reads actually COST, priced per checkpoint
        # with the same function that put them into ``total_input_cost_usd``.
        # Consumers need it to take reads out of the input bill, and cannot
        # derive it from ``cache_savings_usd``: the read discount is not a
        # fixed multiple of the read cost (reads bill at 0.1x on most models,
        # 0.05x or 0.025x on others), so "discount / 9" misprices exactly the
        # models with the steepest cache discount.
        read_cost_per_token: dict[str, float] = {}

        def _read_cost(model: str, reads: int) -> float | None:
            if reads <= 0:
                return 0.0
            # Checkpoints written before per-model attribution carry no model,
            # so their reads cannot be priced the way the request was. Report
            # the bucket's read cost as unknown rather than guess.
            if model == MODEL_UNKNOWN:
                return None
            if model not in read_cost_per_token:
                read_cost_per_token[model] = (
                    _estimate_input_cost_usd(model, 1_000_000, cache_read_tokens=1_000_000)
                    / 1_000_000
                )
            return reads * read_cost_per_token[model]

        def _add_cache(
            target: dict[str, Any], reads: int, discount: float, cost: float | None
        ) -> None:
            target["cache_read_tokens_delta"] += reads
            target["cache_savings_usd_delta"] = round(
                target["cache_savings_usd_delta"] + discount, 6
            )
            if cost is None or target["cache_read_cost_usd_delta"] is None:
                target["cache_read_cost_usd_delta"] = None
            else:
                target["cache_read_cost_usd_delta"] = round(
                    target["cache_read_cost_usd_delta"] + cost, 6
                )

        for point in history:
            timestamp = _parse_timestamp(point["timestamp"])
            if timestamp is None:
                continue

            bucket_start = _bucket_start(timestamp, bucket)

            bucket_key = _to_utc_iso(bucket_start)
            total_tokens_saved = _coerce_int(point.get("total_tokens_saved"))
            total_usd = _coerce_float(point.get("compression_savings_usd"))
            total_input_tokens = _coerce_int(point.get("total_input_tokens"))
            total_input_cost_usd = _coerce_float(point.get("total_input_cost_usd"))
            total_output_tokens = _coerce_int(point.get("output_tokens_saved"))
            total_output_usd = _coerce_float(point.get("output_savings_usd"))
            total_tool_tokens = _coerce_int(point.get("tool_tokens_saved"))
            total_tool_usd = _coerce_float(point.get("tool_schema_savings_usd"))
            total_output_cost_usd = _coerce_float(point.get("total_output_cost_usd"))
            delta_tokens = max(total_tokens_saved - prev_total_tokens, 0)
            delta_usd = max(total_usd - prev_total_usd, 0.0)
            delta_input_tokens = max(total_input_tokens - prev_total_input_tokens, 0)
            delta_input_cost_usd = max(
                total_input_cost_usd - prev_total_input_cost_usd,
                0.0,
            )

            delta_output_tokens = max(total_output_tokens - prev_output_tokens, 0)
            delta_output_usd = max(total_output_usd - prev_output_usd, 0.0)
            delta_tool_tokens = max(total_tool_tokens - prev_tool_tokens, 0)
            delta_tool_usd = max(total_tool_usd - prev_tool_usd, 0.0)
            delta_output_cost_usd = max(total_output_cost_usd - prev_output_cost_usd, 0.0)

            total_cache_read_tokens = _coerce_int(point.get("cache_read_tokens"))
            total_cache_savings_usd = _coerce_float(point.get("cache_savings_usd"))
            delta_cache_read_tokens = max(total_cache_read_tokens - prev_cache_read_tokens, 0)
            delta_cache_savings_usd = max(total_cache_savings_usd - prev_cache_savings_usd, 0.0)
            prev_cache_read_tokens = total_cache_read_tokens
            prev_cache_savings_usd = total_cache_savings_usd
            model = _normalize_model(point.get("model"))
            delta_cache_read_cost_usd = _read_cost(model, delta_cache_read_tokens)

            prev_total_tokens = total_tokens_saved
            prev_total_usd = total_usd
            prev_total_input_tokens = total_input_tokens
            prev_total_input_cost_usd = total_input_cost_usd
            prev_output_tokens = total_output_tokens
            prev_output_usd = total_output_usd
            prev_tool_tokens = total_tool_tokens
            prev_tool_usd = total_tool_usd
            prev_output_cost_usd = total_output_cost_usd

            entry = aggregated.setdefault(
                bucket_key,
                {
                    "timestamp": bucket_key,
                    "tokens_saved": 0,
                    "compression_savings_usd_delta": 0.0,
                    "total_tokens_saved": total_tokens_saved,
                    "compression_savings_usd": total_usd,
                    "total_input_tokens_delta": 0,
                    "total_input_tokens": total_input_tokens,
                    "total_input_cost_usd_delta": 0.0,
                    "total_input_cost_usd": total_input_cost_usd,
                    "output_tokens_saved_delta": 0,
                    "output_savings_usd_delta": 0.0,
                    "tool_tokens_saved_delta": 0,
                    "tool_schema_savings_usd_delta": 0.0,
                    "tool_tokens_saved": total_tool_tokens,
                    "tool_schema_savings_usd": total_tool_usd,
                    "total_output_cost_usd_delta": 0.0,
                    "total_output_cost_usd": total_output_cost_usd,
                    **_empty_cache_delta(),
                    "by_provider": {},
                    "by_agent": {},
                    "by_model": {},
                },
            )
            entry["tokens_saved"] += delta_tokens
            entry["compression_savings_usd_delta"] = round(
                entry["compression_savings_usd_delta"] + delta_usd,
                6,
            )
            entry["total_input_tokens_delta"] += delta_input_tokens
            entry["total_input_cost_usd_delta"] = round(
                entry["total_input_cost_usd_delta"] + delta_input_cost_usd,
                6,
            )
            entry["total_tokens_saved"] = total_tokens_saved
            entry["compression_savings_usd"] = round(total_usd, 6)
            entry["total_input_tokens"] = total_input_tokens
            entry["total_input_cost_usd"] = round(total_input_cost_usd, 6)
            entry["output_tokens_saved_delta"] += delta_output_tokens
            entry["output_savings_usd_delta"] = round(
                entry["output_savings_usd_delta"] + delta_output_usd,
                6,
            )
            entry["tool_tokens_saved_delta"] += delta_tool_tokens
            entry["tool_schema_savings_usd_delta"] = round(
                entry["tool_schema_savings_usd_delta"] + delta_tool_usd,
                6,
            )
            entry["tool_tokens_saved"] = total_tool_tokens
            entry["tool_schema_savings_usd"] = round(total_tool_usd, 6)
            entry["total_output_cost_usd_delta"] = round(
                entry["total_output_cost_usd_delta"] + delta_output_cost_usd,
                6,
            )
            entry["total_output_cost_usd"] = round(total_output_cost_usd, 6)
            _add_cache(
                entry, delta_cache_read_tokens, delta_cache_savings_usd, delta_cache_read_cost_usd
            )

            # Attribute this checkpoint's delta to the provider that produced
            # it. Each checkpoint comes from a single request, so its delta is
            # wholly owned by one provider. Skip no-op checkpoints so providers
            # only appear in a bucket where they actually moved a counter.
            if (
                delta_tokens
                or delta_usd
                or delta_input_tokens
                or delta_input_cost_usd
                or delta_cache_read_tokens
            ):
                provider = _normalize_provider(point.get("provider"))
                prov = entry["by_provider"].setdefault(
                    provider,
                    {
                        "tokens_saved": 0,
                        "compression_savings_usd_delta": 0.0,
                        "total_input_tokens_delta": 0,
                        "total_input_cost_usd_delta": 0.0,
                        **_empty_cache_delta(),
                    },
                )
                _add_cache(
                    prov,
                    delta_cache_read_tokens,
                    delta_cache_savings_usd,
                    delta_cache_read_cost_usd,
                )
                prov["tokens_saved"] += delta_tokens
                prov["compression_savings_usd_delta"] = round(
                    prov["compression_savings_usd_delta"] + delta_usd,
                    6,
                )
                prov["total_input_tokens_delta"] += delta_input_tokens
                prov["total_input_cost_usd_delta"] = round(
                    prov["total_input_cost_usd_delta"] + delta_input_cost_usd,
                    6,
                )

                # Same single-owner attribution by agent. Providers cannot
                # separate clients that share an upstream (Claude Code vs
                # OpenCode both hit anthropic; Codex vs OpenCode both hit
                # openai), so dashboards need this dimension for honest
                # per-connector rows.
                agent = _normalize_agent(point.get("agent"))
                agent_entry = entry["by_agent"].setdefault(
                    agent,
                    {
                        "tokens_saved": 0,
                        "compression_savings_usd_delta": 0.0,
                        "total_input_tokens_delta": 0,
                        "total_input_cost_usd_delta": 0.0,
                        **_empty_cache_delta(),
                    },
                )
                _add_cache(
                    agent_entry,
                    delta_cache_read_tokens,
                    delta_cache_savings_usd,
                    delta_cache_read_cost_usd,
                )
                agent_entry["tokens_saved"] += delta_tokens
                agent_entry["compression_savings_usd_delta"] = round(
                    agent_entry["compression_savings_usd_delta"] + delta_usd,
                    6,
                )
                agent_entry["total_input_tokens_delta"] += delta_input_tokens
                agent_entry["total_input_cost_usd_delta"] = round(
                    agent_entry["total_input_cost_usd_delta"] + delta_input_cost_usd,
                    6,
                )

                mod = entry["by_model"].setdefault(
                    model,
                    {
                        "tokens_saved": 0,
                        "compression_savings_usd_delta": 0.0,
                        "total_input_tokens_delta": 0,
                        "total_input_cost_usd_delta": 0.0,
                        **_empty_cache_delta(),
                    },
                )
                _add_cache(
                    mod, delta_cache_read_tokens, delta_cache_savings_usd, delta_cache_read_cost_usd
                )
                mod["tokens_saved"] += delta_tokens
                mod["compression_savings_usd_delta"] = round(
                    mod["compression_savings_usd_delta"] + delta_usd,
                    6,
                )
                mod["total_input_tokens_delta"] += delta_input_tokens
                mod["total_input_cost_usd_delta"] = round(
                    mod["total_input_cost_usd_delta"] + delta_input_cost_usd,
                    6,
                )

        return list(aggregated.values())
