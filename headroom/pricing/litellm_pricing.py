"""LiteLLM-based pricing for model cost estimation.

Uses LiteLLM's community-maintained model cost database instead of
hardcoded values. This provides up-to-date pricing for 100+ models.

See: https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, TypeVar

from headroom.offline import pin_litellm_cost_map_local
from headroom.price_table_generation import (
    advance_price_table_generation,
    price_table_generation,
    stale_lookups_in_flight,
    tracked_lookup,
)
from headroom.pricing.deepseek_tiers import (
    LEGACY_MODEL_IDS,
    OFF_PEAK_RATES_PER_1M,
)
from headroom.pricing.deepseek_tiers import (
    rates_for as _deepseek_rates_for,
)
from headroom.pricing.litellm_model_resolution import (
    pricing_lookup_candidates,
    resolve_litellm_model_name,
)
from headroom.utils import remember_bounded

# litellm calls `dotenv.load_dotenv()` during its own import, which loads
# the project `.env` into `os.environ`. We don't want that side effect —
# importing a pricing helper should not silently leak API keys into the
# process. Snapshot `os.environ` around the import and undo any keys
# litellm added. The module itself is fully imported and cached in
# `sys.modules`; subsequent `import litellm` calls hit the cache and
# don't re-run the dotenv side effect.
#
# Under HEADROOM_OFFLINE, litellm must also stay on its bundled pricing table
# rather than fetch one from GitHub during that import.
pin_litellm_cost_map_local()

try:
    import os as _os

    _env_snapshot = set(_os.environ)
    import litellm

    for _leaked_key in set(_os.environ) - _env_snapshot:
        del _os.environ[_leaked_key]
    del _env_snapshot, _os

    # Probing an unknown model makes litellm print() its "Provider List"
    # banner to stdout, which corrupts `headroom perf --format json`.
    litellm.suppress_debug_info = True

    LITELLM_AVAILABLE = True
except ImportError:
    litellm = None  # type: ignore[assignment]
    LITELLM_AVAILABLE = False

# Least-recently-used first. Keyed by the price-table generation and the
# client-supplied model name (see headroom.price_table_generation), so the
# entry count is capped (#4479); an evicted name is simply resolved again.
_resolved_model_cache: dict[tuple[int, str], str] = {}
_RESOLVED_MODEL_CACHE_MAXSIZE = 256

logger = logging.getLogger("headroom.pricing")

# --- Gateway model-name resolution ---------------------------------------
# When Headroom sits behind a gateway (Kong, LiteLLM, ...) that aliases model
# names, the raw client name it sees (e.g. "claude-opus") is not a priced key
# in litellm.model_cost, so dollar savings read $0. HEADROOM_MODEL_ALIAS_MAP is
# an optional, gateway-agnostic, fail-soft static JSON map {client_name: target}
# that reduces that name to a priced model_cost key (trying the target as-is and
# with a bedrock/ or vertex_ai/ provider prefix stripped). Unset -> behavior is
# identical to today's bare-prefix resolution; pricing never breaks.
_GATEWAY_PROVIDER_PREFIXES = ("bedrock/", "vertex_ai/")


def _static_alias_map() -> dict[str, str]:
    raw = os.environ.get("HEADROOM_MODEL_ALIAS_MAP", "").strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except ValueError:
        logger.debug("invalid HEADROOM_MODEL_ALIAS_MAP JSON", exc_info=True)
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): str(v) for k, v in data.items() if k and v}


def alias_target(model: str) -> str:
    """The model ``HEADROOM_MODEL_ALIAS_MAP`` maps ``model`` to, or ``model`` itself."""
    return _static_alias_map().get(model, model)


def _reduce_to_priced_key(target: str) -> str | None:
    """Reduce a gateway target to a priced litellm.model_cost key, or None."""
    if not LITELLM_AVAILABLE or litellm is None:
        return None
    candidates = [target]
    for prefix in _GATEWAY_PROVIDER_PREFIXES:
        if target.startswith(prefix):
            candidates.append(target[len(prefix) :])
    for candidate in candidates:
        info = litellm.model_cost.get(candidate)
        if info and info.get("input_cost_per_token") is not None:
            return candidate
    return None


def resolve_litellm_model(model: str) -> str:
    """Resolve model name to one LiteLLM recognizes, adding provider prefix if needed.
    Results are cached per model name to avoid blocking the event loop
    with repeated synchronous litellm lookups.

    When HEADROOM_MODEL_ALIAS_MAP is configured, a raw client name / group alias
    is first reduced to a priced model_cost key; otherwise this falls through to
    the bare-prefix rules. Shared by the live (cost.py) and persisted
    (savings_tracker) pricing paths so both figures price identically.
    """
    key = (price_table_generation(), model)
    cached = _resolved_model_cache.get(key)
    if cached is not None:
        remember_bounded(_resolved_model_cache, key, cached, _RESOLVED_MODEL_CACHE_MAXSIZE)
        return cached
    priced: str | None = None
    alias = _static_alias_map()
    if alias:
        priced = _reduce_to_priced_key(alias_target(model))
    stale = stale_lookups_in_flight()  # see GenerationCached.__call__
    resolved = priced if priced is not None else _resolve_litellm_model_uncached(model)
    if not stale:
        remember_bounded(_resolved_model_cache, key, resolved, _RESOLVED_MODEL_CACHE_MAXSIZE)
    return resolved


#: ``(table, its size, lowercase key -> key)`` for the price table Headroom
#: last indexed. Read and written as one tuple, so an index is only ever used
#: with the table it was built from: one built from a table since replaced or
#: grown is rebuilt, never consulted.
_catalog_index: tuple[dict[str, Any], int, dict[str, str]] | None = None


def publish_price_table(catalog: dict[str, Any]) -> None:
    """Install ``catalog`` as LiteLLM's price table, and publish Headroom's index of it.

    ``catalog`` is a document as LiteLLM publishes it (``alias_of`` rows
    included). LiteLLM builds the table from it, with a model and its aliases as
    one row, and writes every ``register_model`` call (Headroom's DeepSeek rows,
    an operator's negotiated prices) on top, so a registered price covers the
    aliases too. Raises ``ValueError`` when LiteLLM cannot do that or refuses
    the catalog; the current table then stands.

    These are the steps of LiteLLM's own ``install_model_cost_map``, except that
    the registrations are written before the table is bound as well as after.
    LiteLLM binds first, so a request priced in between would be booked at the
    public rate.

    The generation advances after the table is bound, then LiteLLM's caches of
    the old one are dropped. The publication counts as a lookup of the old
    generation until it returns, so nothing is memoised under the new one while
    LiteLLM's caches may still hold old rows (see
    :func:`~headroom.price_table_generation.stale_lookups_in_flight`); a lookup
    of the old table that stores rows after the drop is itself still in flight,
    and drops them on its way out (:func:`call_litellm`). A caller with more
    caches to clear after this holds :func:`tracked_lookup` across them too.
    """
    global _catalog_index
    source = litellm_catalog_source()
    if source is None:
        raise ValueError("this litellm cannot install a price catalog and keep registered prices")
    document = json.dumps(catalog).encode()
    with tracked_lookup():
        installed = source.model_cost_inputs.install(document)
        refused = getattr(installed, "reason", None)
        if refused is not None:
            raise ValueError(f"litellm refused the price catalog: {refused}")
        rows = source._rows_with_rules_set(installed)
        _write_registrations(rows)
        source.adopt_model_cost_map(rows)
        table = litellm.model_cost
        _catalog_index = (table, len(table), {key.lower(): key for key in table})
        advance_price_table_generation()
        invalidate_litellm_lookup_caches()


def _write_registrations(rows: dict[str, dict[str, Any]]) -> None:
    """Write every ``register_model`` call onto ``rows``, installed but not yet bound.

    LiteLLM's replay only accepts the bound table. What it does expose is each
    row with its registration laid over it, so the fields that differ from the
    listed row are the registered ones. They are collected first because the
    names of one aliased model share a row. A registered block such as
    ``off_peak_pricing`` is merged into the listed one, as the replay does.
    """
    registered = {
        key: {f: v for f, v in effective.items() if rows[key].get(f) != v}
        for key, effective in litellm.utils.catalog_with_runtime_registrations().items()
        if key in rows
    }
    for key, fields in registered.items():
        row = rows[key]
        for field, value in fields.items():
            listed = row.get(field)
            if isinstance(listed, dict) and isinstance(value, dict):
                value = {**listed, **value}
            row[field] = value


def litellm_catalog_source() -> Any | None:
    """LiteLLM's cost-map module, or None on a release that cannot replay registrations.

    Every LiteLLM Headroom's requirement allows (>= 1.114.2) can. An older one
    forced in past the requirement keeps no record of registered prices, so a
    refresh there would replace them. A release that renames these parts is
    treated the same way: no refresh, rather than one that loses prices.
    """
    core = getattr(litellm, "litellm_core_utils", None)
    source = getattr(core, "get_model_cost_map", None)
    inputs = getattr(source, "model_cost_inputs", None)
    needed = (
        getattr(inputs, "install", None),
        getattr(getattr(litellm, "utils", None), "catalog_with_runtime_registrations", None),
        getattr(source, "_rows_with_rules_set", None),
        getattr(source, "adopt_model_cost_map", None),
    )
    return source if all(callable(part) for part in needed) else None


def invalidate_litellm_lookup_caches() -> None:
    """Drop LiteLLM's lowercase name index and the model-info caches it clears with it."""
    invalidate = getattr(
        getattr(litellm, "utils", None), "_invalidate_model_cost_lowercase_map", None
    )
    if invalidate is not None:
        invalidate()


_T = TypeVar("_T")


def call_litellm(fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
    """Call a LiteLLM lookup, then drop LiteLLM's caches if a price refresh landed meanwhile.

    LiteLLM memoises model info (rates, limits) in caches a refresh clears. In
    1.101 they are not keyed on the table, so a lookup that read the old table
    and returns after that clear stores the old rows again, for every later
    caller. The lookup that overlapped the refresh clears them on its way out.
    """
    with tracked_lookup() as generation:
        try:
            return fn(*args, **kwargs)
        finally:
            if price_table_generation() != generation:
                invalidate_litellm_lookup_caches()


def catalog_key(name: str) -> str | None:
    """The ``litellm.model_cost`` key for ``name``, matched case-insensitively after a refresh.

    Headroom looks names up through this, then hands LiteLLM the exact key, so
    LiteLLM's own lowercase index is never consulted. That index is a global
    LiteLLM rebuilds without a lock: a lookup rebuilding it while a price
    refresh replaces the table can store an index of the old table, hiding the
    refreshed models from mixed-case names. ``None`` when no key matches.
    """
    global _catalog_index
    if not LITELLM_AVAILABLE:
        return None
    table = litellm.model_cost
    if name in table:
        return name
    if price_table_generation() == 0:
        # No refresh has run, so LiteLLM's index is current: match exactly, as
        # Headroom did before live prices, and leave the rest to LiteLLM.
        return None
    index = _catalog_index
    if index is None or index[0] is not table or index[1] != len(table):
        try:
            index = (table, len(table), {key.lower(): key for key in table})
        except RuntimeError:  # something grew the table in place mid-scan
            return None
        _catalog_index = index
    key = index[2].get(name.lower())
    return key if key is not None and key in table else None


def _resolve_litellm_model_uncached(model: str) -> str:
    """Uncached resolution — called once per unique model name."""
    if not LITELLM_AVAILABLE:
        return model

    def is_known_model(candidate: str) -> bool:
        try:
            call_litellm(
                litellm.cost_per_token,
                model=catalog_key(candidate) or candidate,
                prompt_tokens=1,
                completion_tokens=0,
            )
            return True
        except Exception:
            return False

    resolved = resolve_litellm_model_name(model, is_known_model)
    return catalog_key(resolved) or resolved


#: Bare names Claude Code sends that LiteLLM lists only under a provider prefix.
_PREFIXED_SOURCES = {"MiniMax-M3": "minimax/MiniMax-M3"}
#: The bare rows :func:`_register_minimax_pricing` made from their prefixed row,
#: until a refreshed table lists the bare name itself.
_mirrored_bare_rows: set[str] = set()


def _register_litellm_rows(rows: dict[str, dict[str, Any]]) -> None:
    """Register pricing overrides with LiteLLM so they survive cost-map reloads.

    litellm >= 1.113 loads the bundled cost map at import time and replaces
    ``litellm.model_cost`` asynchronously once its background fetch of the
    remote catalog completes. Direct dict assignments to ``litellm.model_cost``
    are wiped out by that swap, whereas ``litellm.register_model()`` (default
    ``persist_across_reloads=True``) records the overrides so litellm replays
    them on top of every newly adopted map.

    Falls back to direct dict assignment when ``litellm`` is a test double
    without ``register_model``.
    """
    register = getattr(litellm, "register_model", None)
    if callable(register):
        register(rows)
        for key, pricing in rows.items():
            if key not in litellm.model_cost:
                litellm.model_cost[key] = dict(pricing)
        return
    for key, pricing in rows.items():
        litellm.model_cost[key] = {
            **litellm.model_cost.get(key, {}),
            **pricing,
        }


def _register_minimax_pricing() -> None:
    """Pre-register MiniMax-M3 in litellm.model_cost from `minimax/MiniMax-M3`.

    The proxy receives the bare model name `MiniMax-M3` from Claude Code.
    LiteLLM's community pricing database only stores it under the
    `minimax/MiniMax-M3` key. The resolver's `minimax-` prefix rule
    handles the lookup; this pre-registration is a safety net so
    `estimate_cost()` succeeds even if (a) the resolver cache is cold,
    or (b) LiteLLM drops the prefixed entry in a future release.
    Pricing mirrors the upstream DB (input $0.60/M, output $2.40/M,
    cache read $0.12/M as of 2026-06). Each bare row made here is recorded,
    so a price refresh keeps it in step with its prefixed row
    (:func:`mirrored_aliases`) until LiteLLM lists the bare name itself.
    """
    if not LITELLM_AVAILABLE:
        return
    for bare, source in _PREFIXED_SOURCES.items():
        if source in litellm.model_cost and bare not in litellm.model_cost:
            # Intentionally not register_model: a persistent registration would
            # pin this snapshot over every LiteLLM cost-map reload, masking a
            # refreshed prefixed price. A reload drops the bare row instead and
            # lookups fall through to the prefixed one.
            litellm.model_cost[bare] = dict(litellm.model_cost[source])
            _mirrored_bare_rows.add(bare)


def mirrored_aliases(catalog: dict[str, Any]) -> dict[str, dict[str, str]]:
    """``alias_of`` rows tying the bare rows Headroom made to their prefixed rows in ``catalog``."""
    return {
        bare: {"alias_of": source}
        for bare in _mirrored_bare_rows
        if (source := _PREFIXED_SOURCES[bare]) in catalog
    }


def release_mirrored_rows(supplied: Iterable[str]) -> None:
    """Stop mirroring the bare names LiteLLM's table now ``supplied`` itself."""
    _mirrored_bare_rows.difference_update(supplied)


_register_minimax_pricing()


@dataclass
class LiteLLMModelPricing:
    """Pricing information from LiteLLM's database.

    All costs are in USD per 1 million tokens.
    """

    model: str
    input_cost_per_1m: float
    output_cost_per_1m: float
    max_tokens: int | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    supports_vision: bool = False
    supports_function_calling: bool = False
    # Prompt-cache traffic, where LiteLLM knows it. ``None`` means "not published
    # for this model", which is distinct from 0.0 ("free"): the 1h write rate in
    # particular is absent for most models, and a caller that needs it must either
    # derive it (see :mod:`headroom.pricing.cache_ttl`) or report that it could not.
    cache_read_per_1m: float | None = None
    cache_write_5m_per_1m: float | None = None
    cache_write_1h_per_1m: float | None = None


def get_litellm_model_cost() -> dict[str, Any]:
    """Get LiteLLM's full model cost dictionary.

    Returns:
        Dictionary mapping model names to their pricing/capability info.
        Empty dict if litellm is not installed.
    """
    if not LITELLM_AVAILABLE:
        return {}
    return litellm.model_cost  # type: ignore[no-any-return]


def get_model_pricing(model: str) -> LiteLLMModelPricing | None:
    """Get pricing for a model from LiteLLM's database.

    Args:
        model: Model name (e.g., 'gpt-4o', 'claude-3-5-sonnet-20241022').

    Returns:
        LiteLLMModelPricing if found, None if not found or litellm not installed.
    """
    if not LITELLM_AVAILABLE:
        return None
    cost_data = litellm.model_cost

    info = None
    for candidate in pricing_lookup_candidates(model):
        info = cost_data.get(catalog_key(candidate) or candidate)
        if info is not None:
            break

    if info is None:
        return None

    # LiteLLM stores cost per token, convert to per 1M
    input_per_token = info.get("input_cost_per_token", 0) or 0
    output_per_token = info.get("output_cost_per_token", 0) or 0

    return LiteLLMModelPricing(
        model=model,
        input_cost_per_1m=input_per_token * 1_000_000,
        output_cost_per_1m=output_per_token * 1_000_000,
        max_tokens=info.get("max_tokens"),
        max_input_tokens=info.get("max_input_tokens"),
        max_output_tokens=info.get("max_output_tokens"),
        supports_vision=info.get("supports_vision", False),
        supports_function_calling=info.get("supports_function_calling", False),
        cache_read_per_1m=_per_1m(info.get("cache_read_input_token_cost")),
        cache_write_5m_per_1m=_per_1m(info.get("cache_creation_input_token_cost")),
        cache_write_1h_per_1m=_per_1m(info.get("cache_creation_input_token_cost_above_1hr")),
    )


def _per_1m(cost_per_token: object) -> float | None:
    """Scale a LiteLLM per-token cost to per-1M, preserving "not published".

    ``None`` in, ``None`` out — the absence of a rate is information and must not
    collapse into 0.0, which would read as free.
    """
    if not isinstance(cost_per_token, (int, float, str)):
        return None
    try:
        return float(cost_per_token) * 1_000_000
    except (TypeError, ValueError):
        return None


def pricing_per_1m(model: str) -> tuple[float, float] | None:
    """``(input, output)`` USD per 1M tokens from LiteLLM, or ``None``.

    The tuple shape providers already use for their own tables, so a provider can
    prefer this over a hand-maintained copy with a single call. ``None`` means
    "LiteLLM can't answer" — either it isn't installed or it doesn't know the
    model — which is the provider's cue to fall back.

    A found-but-zero price is returned as ``0.0`` rather than treated as missing:
    some models genuinely are free, and ``savings_ledger`` already made this call
    (see its note on "a legitimate 0.0 for genuinely free (0-priced) models").
    """
    pricing = get_model_pricing(model)
    if pricing is None:
        return None
    # LiteLLM stores cost per token, so the x1e6 conversion leaves float noise
    # ($0.4/1M arrives as 0.39999999999999997). Round at this boundary: 6 places
    # is finer than any published rate and keeps the value printable.
    return (round(pricing.input_cost_per_1m, 6), round(pricing.output_cost_per_1m, 6))


def estimate_cost(
    model: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> float | None:
    """Estimate cost for a model using LiteLLM's pricing.

    Args:
        model: Model name.
        input_tokens: Number of input tokens.
        output_tokens: Number of output tokens.

    Returns:
        Estimated cost in USD, or None if model not found.
    """
    pricing = get_model_pricing(model)
    if pricing is None:
        return None

    input_cost = (input_tokens / 1_000_000) * pricing.input_cost_per_1m
    output_cost = (output_tokens / 1_000_000) * pricing.output_cost_per_1m
    return input_cost + output_cost


def estimate_cost_from_tokens(
    model: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cached_tokens: int = 0,
    now: datetime | None = None,
) -> float | None:
    """Cost for one request from token counts, using LiteLLM's own cost model.

    Prefer this over :func:`estimate_cost` whenever a request may carry cached
    tokens or exceed a model's long-context threshold. Flat per-1M rates cannot
    express either: cache reads bill at their own rate, and on Anthropic's
    Sonnet 4 / 4.5 family a prompt over 200K re-prices the *whole* request --
    input, output and cache alike. ``litellm.cost_per_token`` applies both.

    DeepSeek flash/pro do not go through litellm at all: the vendor prices them
    on Beijing peak/off-peak tiers (see
    :mod:`headroom.pricing.deepseek_tiers`), and ``now`` selects the tier. A
    ``now`` of ``None`` reads the wall clock, which is what live traffic wants.

    ``input_tokens`` is the TOTAL prompt, ``cached_tokens`` included. LiteLLM
    subtracts the cached portion itself and tests the long-context threshold
    against the total, so passing a cache-exclusive count would both
    double-discount the cached tokens and understate the threshold.

    Returns ``None`` when LiteLLM is unavailable or doesn't know the model --
    the caller's cue to fall back to its own table. The DeepSeek flash/pro ids
    priced by the tier branch above are the exception: they never reach
    LiteLLM, so they are priced the same way whether or not it is installed.
    """
    # DeepSeek flash/pro are priced from the vendor's peak/off-peak card, which
    # litellm cannot express: model_cost holds one flat rate per model. The tier
    # is selected from the request instant, so this runs before - and without -
    # litellm.
    tier = _deepseek_rates_for(model, now)
    if tier is not None:
        uncached = max(input_tokens - cached_tokens, 0)
        return (
            (uncached / 1_000_000) * tier.input_per_1m
            + (cached_tokens / 1_000_000) * tier.cache_hit_per_1m
            + (output_tokens / 1_000_000) * tier.output_per_1m
        )

    if not LITELLM_AVAILABLE:
        return None
    candidate = next((c for c in pricing_lookup_candidates(model) if c in litellm.model_cost), None)
    if candidate is None:
        return None
    try:
        prompt_cost, completion_cost = call_litellm(
            litellm.cost_per_token,
            model=candidate,
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
            cache_read_input_tokens=cached_tokens,
        )
    except Exception as exc:  # pragma: no cover - depends on litellm internals
        logger.debug("litellm.cost_per_token failed for %s: %s", candidate, exc)
        return None
    return float(prompt_cost) + float(completion_cost)


def list_available_models() -> list[str]:
    """List all models with pricing info in LiteLLM's database.

    Returns:
        List of model names. Empty list if litellm not installed.
    """
    if not LITELLM_AVAILABLE:
        return []
    return list(litellm.model_cost.keys())


# ============================================================
# DeepSeek pricing injection
# ============================================================
#
# The vendor prices DeepSeek flash/pro on Beijing peak/off-peak tiers. litellm's
# model_cost holds one flat rate per model, so these keys carry the OFF-PEAK
# figure - the same choice the rest of Headroom's flat tables make - and
# estimate_cost_from_tokens() prices real requests from the tier module instead.
# The per-token figures are derived from OFF_PEAK_RATES_PER_1M, so a rate change
# in deepseek_tiers moves this table with it.
#
# These rows are assigned, not fill-if-absent: upstream ships deepseek-flash at
# the PEAK rate ($0.30/$1.20), so a fill-if-absent rule would make the flat
# figure depend on the installed litellm version.


def _deepseek_flat_row(canonical: str) -> dict[str, float | str | int]:
    """Off-peak litellm row for ``canonical``, derived from the tier table."""
    cache_hit, miss, out = OFF_PEAK_RATES_PER_1M[canonical]
    per_token = 1_000_000
    return {
        "input_cost_per_token": miss / per_token,
        "output_cost_per_token": out / per_token,
        "cache_read_input_token_cost": cache_hit / per_token,
        "input_cost_per_token_cache_hit": cache_hit / per_token,
        "litellm_provider": "deepseek",
        "max_tokens": 393_216,
        "max_input_tokens": 1_000_000,
        # 393_216 = 384 x 1024; the vendor page states the same cap as "384K".
        "max_output_tokens": 393_216,
    }


#: litellm ids → the tier-table id whose off-peak row prices them: every current
#: id maps to itself, and the retired ids resolve through ``LEGACY_MODEL_IDS``,
#: so a new retired id reaches this table without a second edit.
_DEEPSEEK_LITELLM_IDS: dict[str, str] = {
    **{model_id: model_id for model_id in OFF_PEAK_RATES_PER_1M},
    **LEGACY_MODEL_IDS,
}

_DEEPSEEK_V4_PRICING: dict[str, dict[str, float | str | int]] = {
    model_id: _deepseek_flat_row(canonical) for model_id, canonical in _DEEPSEEK_LITELLM_IDS.items()
}


def _inject_deepseek_pricing() -> None:
    """Register DeepSeek off-peak flat rows into litellm's ``model_cost``.

    Upstream litellm may already define some of these ids - at the vendor's peak
    rate - so every key is registered rather than skipped, which keeps the flat
    figure identical across litellm versions and across asynchronous cost-map
    reloads. Both bare and provider-prefixed keys are written because
    ``resolve_litellm_model()`` resolves DeepSeek ids through its ``deepseek/``
    prefix rule.

    Each row is merged over whatever upstream holds for that key: our cost and
    cap fields win by construction, while unrelated upstream metadata (capability
    flags, fields we do not set) survives. Fresh dicts are passed so the
    injected rows stay independent of ``_DEEPSEEK_V4_PRICING``.
    """
    if not LITELLM_AVAILABLE:
        return
    rows: dict[str, dict[str, Any]] = {}
    for model_name, pricing in _DEEPSEEK_V4_PRICING.items():
        rows[model_name] = dict(pricing)
        rows[f"deepseek/{model_name}"] = dict(pricing)
    _register_litellm_rows(rows)


_inject_deepseek_pricing()
