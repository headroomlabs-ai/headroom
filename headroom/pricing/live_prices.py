"""Keep LiteLLM's price table current in a running proxy.

LiteLLM prices from a table bundled with each of its releases, and only
downloads the current one during ``import litellm`` when
``LITELLM_LOCAL_MODEL_COST_MAP`` is unset. Enterprise launchers set it, because
that import-time download stalled proxy startup behind TLS-inspecting proxies
for up to 25 seconds. The bundled table then goes stale: litellm 1.101.6 has no
``claude-opus-5-5``, so its savings fell back to a flat default rate.

The proxy's lifespan runs :func:`refresh_periodically`, which fetches the current
table once the proxy is serving and again every day, and merges it into
``litellm.model_cost``. Startup never waits on it, and a failed fetch leaves the
bundled table in place. Each ``--workers`` process has its own table and fetches
its own copy. A proxy without the launcher pin has already downloaded the table
during import, so its first refresh changes nothing.

Off unless ``HEADROOM_PRICE_REFRESH`` is ``1``, ``true``, ``on`` or ``yes``, so
an existing deployment prices exactly as before until its operator opts in.
``HEADROOM_OFFLINE``, a missing litellm and one older than Headroom's requirement
always disable it.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import logging
import os
import threading
import urllib.request
from typing import Any

from headroom.price_table_generation import tracked_lookup

logger = logging.getLogger(__name__)

LITELLM_PRICES_URL = (
    "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"
)
REFRESH_INTERVAL_SECONDS = 24 * 3600
_FETCH_TIMEOUT_SECONDS = 15.0
#: A real table lists thousands of models. Anything far smaller is an error
#: page or a truncated download, and must not be merged.
_MIN_MODELS = 1000


def is_price_refresh_enabled() -> bool:
    from headroom.offline import is_offline
    from headroom.pricing.litellm_pricing import LITELLM_AVAILABLE, litellm_catalog_install

    if is_offline() or not LITELLM_AVAILABLE:
        return False
    if os.environ.get("HEADROOM_PRICE_REFRESH", "").strip().lower() not in {
        "1",
        "on",
        "true",
        "yes",
    }:
        return False
    if litellm_catalog_install() is None:
        logger.warning(
            "event=price_table_refresh_unsupported; HEADROOM_PRICE_REFRESH is set, but this "
            "litellm would lose prices set with register_model. Install litellm >= 1.114.2."
        )
        return False
    return True


def fetch_litellm_prices(timeout: float = _FETCH_TIMEOUT_SECONDS) -> dict[str, Any]:
    """Download and validate LiteLLM's current price table.

    Trusts the same roots as the proxy (OS store, ``HEADROOM_CA_BUNDLE``,
    ``SSL_CERT_FILE``), so corporate TLS inspection works. Raises on any
    failure; :func:`refresh_litellm_prices` decides what a failure means.
    """
    from headroom.offline import guard_egress
    from headroom.proxy.ssl_context import build_urlopen_context

    guard_egress("LiteLLM price table refresh", LITELLM_PRICES_URL)
    request = urllib.request.Request(
        LITELLM_PRICES_URL,
        headers={"Accept": "application/json", "User-Agent": "headroom-price-refresh"},
    )
    context = build_urlopen_context()
    with urllib.request.urlopen(request, timeout=timeout, context=context) as response:  # noqa: S310 - fixed https URL
        table = json.loads(response.read().decode("utf-8"))
    models = (
        {k: v for k, v in table.items() if isinstance(v, dict)} if isinstance(table, dict) else {}
    )
    if len(models) < _MIN_MODELS:
        raise ValueError(
            f"LiteLLM price table from {LITELLM_PRICES_URL} lists {len(models)} models, "
            f"expected at least {_MIN_MODELS}"
        )
    return models


def _clear_price_caches() -> None:
    """Forget every model resolution and rate memoised against the old table."""
    from headroom.pricing import litellm_pricing
    from headroom.pricing.counterfactual import long_context_threshold, resolve_rates
    from headroom.proxy.savings_tracker import _resolve_litellm_model

    litellm_pricing._resolved_model_cache.clear()
    resolve_rates.cache_clear()
    long_context_threshold.cache_clear()
    _resolve_litellm_model.cache_clear()


def _hold_registered_prices(catalog: dict[str, Any], current: dict[str, Any]) -> None:
    """Lay prices registered on ``current`` rows onto the same rows of ``catalog``.

    LiteLLM binds an installed table before it replays registrations, so a
    request priced in between would otherwise take the public rate.
    What cannot be told from the live row is left to the replay: blocks such as ``off_peak_pricing``, whose live value mixes registered and
    old public rates, and rows whose alias group changed, where the name a price
    was registered under decides.
    """
    for key, row in current.items():
        fields = getattr(row, "registered_fields", None)
        listed = catalog[key]
        if not fields or "alias_of" in listed:
            continue
        others = (name for name in row.names if name != key)
        if all(catalog.get(name, {}).get("alias_of") == key for name in others):
            held = {f: row[f] for f in fields if f in row and not isinstance(row[f], (dict, list))}
            catalog[key] = {**listed, **held}


def merge_litellm_prices(models: dict[str, Any]) -> int:
    """Merge ``models``, a catalog as LiteLLM publishes it, into LiteLLM's table.

    Each fetched row replaces the current one whole, so a rate upstream has
    retired (a dropped long-context tier) goes with it; a model upstream no
    longer lists keeps its current row. Aliases and registered prices are
    LiteLLM's own to apply (:func:`~headroom.pricing.litellm_pricing.publish_price_table`).
    Returns how many rows changed. Raises ``ValueError`` if LiteLLM refuses the
    catalog.

    The live table is never grown in place. A request thread may be iterating
    it (litellm rebuilds its lowercase name index that way), and growing the
    dict, even in one ``dict.update``, fails that iteration, so the model reads
    as unmapped. A reader already holding the old table finishes on it.
    Headroom's own lookups match names against an index published with the
    table (:func:`~headroom.pricing.litellm_pricing.catalog_key`), so a stale
    copy of LiteLLM's lowercase index, which a lookup overlapping the swap can
    leave behind, never hides a refreshed model from them.
    """
    from headroom.pricing.litellm_pricing import (
        invalidate_litellm_lookup_caches,
        litellm,
        mirrored_aliases,
        publish_price_table,
        release_mirrored_rows,
    )

    if litellm is None:
        return 0
    current = litellm.model_cost
    catalog = {**current, **models}
    # A bare row Headroom copied from a prefixed one follows that row, until
    # the fetched table lists the bare name itself.
    catalog.update({k: v for k, v in mirrored_aliases(catalog).items() if k not in models})
    _hold_registered_prices(catalog, current)
    # Counted as an old-generation lookup until every cache below is cleared,
    # so no rate read in between is memoised under the new generation.
    with tracked_lookup():
        try:
            publish_price_table(catalog)
            release_mirrored_rows(models)
            changed = {k: v for k, v in litellm.model_cost.items() if current.get(k) != v}
            # litellm infers a bare model's provider from per-provider name sets
            # built at import, and caches a lowercase index of the keys; new
            # models need both, or `cost_per_token` cannot place them.
            litellm.add_known_models(changed)
            invalidate_litellm_lookup_caches()
        finally:
            _clear_price_caches()
    return len(changed)


def refresh_litellm_prices() -> int | None:
    """Fetch and merge the current table. Returns rows changed, or None on failure."""
    from headroom.offline import OfflineEgressBlocked, note_refusal

    try:
        changed = merge_litellm_prices(fetch_litellm_prices())
    except OfflineEgressBlocked as blocked:
        note_refusal(blocked, logger)
        return None
    # OSError covers URLError, TLS and timeouts; HTTPException a truncated body;
    # ValueError bad JSON or a table too small to be real.
    except (OSError, http.client.HTTPException, ValueError) as exc:
        logger.warning(
            "event=price_table_refresh_failed url=%s error=%s; savings keep using the "
            "price table bundled with litellm. Unset HEADROOM_PRICE_REFRESH to stop trying.",
            LITELLM_PRICES_URL,
            type(exc).__name__,
        )
        return None
    logger.info("event=price_table_refreshed changed=%d url=%s", changed, LITELLM_PRICES_URL)
    return changed


async def _refresh_in_daemon_thread() -> None:
    """Run one refresh on a daemon thread and wait for it.

    Not asyncio.to_thread: the interpreter joins executor threads at exit,
    so a download in flight at shutdown would hold the process up to the fetch
    timeout after the task was cancelled. A daemon thread is simply abandoned.
    """
    loop = asyncio.get_running_loop()
    finished = loop.create_future()

    def finish() -> None:
        if not finished.done():
            finished.set_result(None)

    def run() -> None:
        try:
            refresh_litellm_prices()
        except Exception:  # a thread boundary: report it, the next run tries again
            logger.exception("event=price_table_refresh_crashed url=%s", LITELLM_PRICES_URL)
        finally:
            try:
                loop.call_soon_threadsafe(finish)
            except RuntimeError:  # the loop closed during shutdown; nobody is waiting
                pass

    threading.Thread(target=run, name="headroom-price-refresh", daemon=True).start()
    await finished


async def refresh_periodically(interval: float = REFRESH_INTERVAL_SECONDS) -> None:
    """Refresh now and then every interval seconds until cancelled."""
    if not is_price_refresh_enabled():
        return
    while True:
        await _refresh_in_daemon_thread()
        await asyncio.sleep(interval)


__all__ = [
    "LITELLM_PRICES_URL",
    "fetch_litellm_prices",
    "is_price_refresh_enabled",
    "merge_litellm_prices",
    "refresh_litellm_prices",
    "refresh_periodically",
]
