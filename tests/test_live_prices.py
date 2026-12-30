"""A running proxy prices models newer than litellm's bundled table.

Enterprise launchers pin litellm to its bundled table, which lacked
``claude-opus-5-5``, so savings for it fell back to a flat default rate. The
proxy now merges LiteLLM's current table in the background.
"""

from __future__ import annotations

import asyncio
import copy
import http.client
import io
import json
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files

import pytest

from tests._dotenv import importorskip_no_env_leak

importorskip_no_env_leak("litellm")

from headroom.pricing import live_prices  # noqa: E402
from headroom.pricing.counterfactual import (  # noqa: E402
    BASIS_CATALOG,
    CacheMix,
    Region,
    price_savings,
)
from headroom.pricing.litellm_pricing import (  # noqa: E402
    _DEEPSEEK_V4_PRICING,
    litellm,
    litellm_catalog_install,
)

NEW_MODEL = "claude-headroom-test-future-9"
NEW_ROW = {
    "litellm_provider": "anthropic",
    "mode": "chat",
    "input_cost_per_token": 4e-06,
    "output_cost_per_token": 2e-05,
    "cache_read_input_token_cost": 2e-07,
    "cache_creation_input_token_cost": 5e-06,
    "cache_creation_input_token_cost_above_1hr": 8e-06,
}


@pytest.fixture
def isolated_catalog(monkeypatch):
    """Undo a merge: the price table, name sets and fallback rules litellm keeps."""
    install = _install_or_skip()
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    name_sets = {name: set(v) for name, v in vars(litellm).items() if isinstance(v, set)}
    by_provider = {k: copy.copy(v) for k, v in litellm.models_by_provider.items()}
    yield
    for name, saved in name_sets.items():
        live = getattr(litellm, name)
        live.clear()
        live.update(saved)
    litellm.models_by_provider.clear()
    litellm.models_by_provider.update(by_provider)
    install(files("litellm").joinpath("model_prices_and_context_window_backup.json").read_bytes())
    live_prices._clear_price_caches()


def _install_or_skip():
    install = litellm_catalog_install()
    if install is None:
        pytest.skip("Headroom does not refresh prices on a litellm older than it requires")
    return install


def _serve(monkeypatch, table: dict) -> list[str]:
    calls: list[str] = []

    def fake_urlopen(request, timeout=None, context=None):
        calls.append(request.full_url)
        return io.BytesIO(json.dumps(table).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return calls


def _price_new_model():
    warm = CacheMix.from_usage(cache_read_tokens=15_000, uncached_input_tokens=10)
    return price_savings(
        1_000, model=NEW_MODEL, mix=warm, region=Region.PREFIX, provider="anthropic"
    )


def test_refresh_prices_a_model_the_bundled_table_lacks(monkeypatch, isolated_catalog):
    before = _price_new_model()  # memoises the miss, as a live proxy would
    table = dict(litellm.model_cost)
    table[NEW_MODEL] = NEW_ROW
    _serve(monkeypatch, table)

    assert live_prices.refresh_litellm_prices() >= 1

    after = _price_new_model()
    assert before.usd == 0.0
    assert after.basis == BASIS_CATALOG
    assert after.usd == pytest.approx(1_000 * 2e-07)
    # The same table again changes nothing: the daily refresh settles.
    assert live_prices.refresh_litellm_prices() == 0


def _add_old_row(row: dict) -> None:
    """List ``NEW_MODEL`` at ``row``, as a table bundled before a refresh would."""
    from headroom.pricing.litellm_pricing import invalidate_litellm_lookup_caches

    litellm.model_cost[NEW_MODEL] = row
    litellm.add_known_models({NEW_MODEL: row})
    invalidate_litellm_lookup_caches()
    live_prices._clear_price_caches()


def _input_rate(model: str, provider: str) -> object:
    """``model``'s input price from ``litellm.get_model_info``, or the error it raised."""
    try:
        return litellm.get_model_info(model, custom_llm_provider=provider)["input_cost_per_token"]
    except Exception as exc:  # noqa: BLE001 - litellm raises a bare Exception when unmapped
        return exc


class _Overlap:
    """Pause one reader thread at a point the test chooses, while a refresh runs.

    Every wait is bounded, the reader is always released, and a reader that
    never reached the pause point is reported, so no test hangs on it.
    """

    def __init__(self, read) -> None:
        self.paused, self._resume = threading.Event(), threading.Event()
        self.results: list[object] = []

        def run() -> None:
            try:
                self.results.append(read())
            except Exception as exc:  # noqa: BLE001 - reported to the test, which asserts on it
                self.results.append(exc)

        self.reader = threading.Thread(target=run)

    def pause_here(self) -> None:
        """Call from the code under test; pauses only the reader thread."""
        if threading.current_thread() is self.reader:
            self.paused.set()
            self._resume.wait(5)

    def resume(self) -> None:
        self._resume.set()

    def refresh_during_read(self, models: dict) -> bool:
        """Start the read, refresh once it pauses, then let it finish. False if it never paused.

        A refresh waits for a reader paused while pricing, so the reader goes on
        once the refresh has either finished or had time to start waiting.
        """
        refresh = threading.Thread(target=live_prices.merge_litellm_prices, args=(models,))
        self.reader.start()
        try:
            reached = self.paused.wait(5)
            if reached:
                refresh.start()
                refresh.join(1)
        finally:
            self.resume()
            self.reader.join(5)
            if refresh.ident is not None:
                refresh.join(5)
        assert not self.reader.is_alive() and not refresh.is_alive()
        return reached


def test_a_resolution_overlapping_a_refresh_is_not_reused_after_it(monkeypatch, isolated_catalog):
    """A name resolved against the old table is not served once the new one is published.

    The pause sits in Headroom's resolver, after it resolved against the old
    table and before it caches the answer, so this holds on every supported
    LiteLLM.
    """
    from headroom.pricing import litellm_pricing
    from headroom.pricing.litellm_pricing import get_model_pricing, resolve_litellm_model

    resolve = litellm_pricing._resolve_litellm_model_uncached
    overlap = _Overlap(lambda: resolve_litellm_model(NEW_MODEL.upper()))

    def resolve_then_pause(model):
        resolved = resolve(model)
        overlap.pause_here()
        return resolved

    monkeypatch.setattr(litellm_pricing, "_resolve_litellm_model_uncached", resolve_then_pause)

    assert overlap.refresh_during_read({NEW_MODEL: NEW_ROW})
    assert overlap.results == [NEW_MODEL.upper()]  # the old table lacked it
    assert resolve_litellm_model(NEW_MODEL.upper()) == NEW_MODEL
    pricing = get_model_pricing(NEW_MODEL.upper())
    assert pricing is not None
    assert pricing.input_cost_per_1m == pytest.approx(NEW_ROW["input_cost_per_token"] * 1e6)


def test_rates_read_during_a_refresh_are_not_reused_after_it(monkeypatch, isolated_catalog):
    """Rates resolved from a row a refresh then replaced are not served afterwards.

    The pause sits in Headroom's rate resolver, after it read the old row and
    before the result is cached.
    """
    from headroom.pricing import counterfactual

    old_rate, new_rate = 9e-06, NEW_ROW["input_cost_per_token"]
    _add_old_row({**NEW_ROW, "input_cost_per_token": old_rate})
    read_row = counterfactual._catalog_row
    overlap = _Overlap(lambda: counterfactual.resolve_rates(NEW_MODEL).uncached)

    def read_then_pause(model):
        row = read_row(model)
        overlap.pause_here()
        return row

    monkeypatch.setattr(counterfactual, "_catalog_row", read_then_pause)

    assert overlap.refresh_during_read({NEW_MODEL: NEW_ROW})
    assert overlap.results == [pytest.approx(old_rate)]
    assert counterfactual.resolve_rates(NEW_MODEL).uncached == pytest.approx(new_rate)


def _inside(function_name: str) -> bool:
    frame = sys._getframe(1)
    while frame is not None:
        if frame.f_code.co_name == function_name:
            return True
        frame = frame.f_back
    return False


class _PausingRow(dict):
    """A catalog row that records, or pauses on, LiteLLM's reads while it memoises model info.

    LiteLLM fetches the row afresh several times while building the info it
    memoises, so only a pause after its last read leaves the build holding the
    old row. A dry run of the same lookup counts the reads.
    """

    overlap: _Overlap | None = None
    pause_at: int | None = None
    reads = 0

    def _read(self, key) -> None:
        if not _inside("_cached_get_model_info"):
            return
        self.reads += 1
        if self.reads == self.pause_at and self.overlap is not None:
            self.overlap.pause_here()

    def __getitem__(self, key):
        self._read(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self._read(key)
        return super().get(key, default)


def test_a_budget_estimate_after_an_overlapping_lookup_uses_the_refreshed_rate(isolated_catalog):
    """LiteLLM's model-info cache cannot keep a rate a refresh replaced.

    LiteLLM 1.101 memoises model info (``_cached_get_model_info``) without
    keying it on the table, so a lookup that read the old row and finished
    after the refresh cleared that cache stored the old rate again, and budget
    estimates kept charging it. The pause sits inside that memoised build,
    after its last read of the row; a LiteLLM without that cache has nothing
    to go stale.
    """
    from headroom.pricing.litellm_pricing import invalidate_litellm_lookup_caches
    from headroom.proxy.cost import CostTracker

    old_rate, new_rate = 9e-06, NEW_ROW["input_cost_per_token"]
    old_row = _PausingRow({**NEW_ROW, "input_cost_per_token": old_rate})
    _add_old_row(old_row)

    def estimate() -> float | None:
        return CostTracker().estimate_cost(NEW_MODEL, input_tokens=1_000_000, output_tokens=0)

    # Dry run: how many reads does the memoised build make?
    assert estimate() == pytest.approx(old_rate * 1_000_000)
    if not old_row.reads:
        pytest.skip("this LiteLLM has no _cached_get_model_info to go stale")
    old_row.pause_at, old_row.reads = old_row.reads, 0
    invalidate_litellm_lookup_caches()
    live_prices._clear_price_caches()
    overlap = _Overlap(estimate)
    old_row.overlap = overlap

    assert overlap.refresh_during_read({NEW_MODEL: NEW_ROW})
    old_row.overlap = None
    assert estimate() == pytest.approx(new_rate * 1_000_000)


def test_a_billing_rate_read_beside_an_overlapping_lookup_is_not_kept(isolated_catalog):
    """A billing rate read while an old-table lookup is still running is not memoised.

    The refresh retires the row's cache-read rate, so billing asks LiteLLM's
    calculator for it. Reader A reads the old row inside LiteLLM's memoised
    model-info build, the refresh lands, and A stores the old info in
    LiteLLM's cache, then holds before its outer lookup returns and clears
    that cache. Reader B resolves billing rates meanwhile and is served the
    retired rate from A's entry. Once A finishes, later lookups must get what
    the refreshed table prices, not B's rate. A LiteLLM without that
    model-info cache has nothing to go stale.
    """
    from headroom.pricing.counterfactual import resolve_rates
    from headroom.pricing.litellm_pricing import call_litellm, invalidate_litellm_lookup_caches

    retired_rate = 9e-06
    old_row = _PausingRow({**NEW_ROW, "cache_read_input_token_cost": retired_rate})
    _add_old_row(old_row)

    def billed_read_rate() -> float:
        rates = resolve_rates(NEW_MODEL, for_billing=True)
        assert rates is not None
        return rates.read

    def clear_all_caches() -> None:
        invalidate_litellm_lookup_caches()
        live_prices._clear_price_caches()

    assert billed_read_rate() == pytest.approx(retired_rate)  # dry run counts the reads
    if not old_row.reads:
        pytest.skip("this LiteLLM has no _cached_get_model_info to go stale")
    old_row.pause_at, old_row.reads = old_row.reads, 0
    clear_all_caches()

    stored, release = threading.Event(), threading.Event()

    def price_then_hold() -> object:
        cost = litellm.cost_per_token(model=NEW_MODEL, prompt_tokens=1, completion_tokens=0)
        stored.set()  # LiteLLM has cached the old info; A's clear has not run
        release.wait(5)
        return cost

    reader_a = _Overlap(lambda: call_litellm(price_then_hold))
    old_row.overlap = reader_a
    new_row = {k: v for k, v in NEW_ROW.items() if k != "cache_read_input_token_cost"}
    reader_a.reader.start()
    try:
        assert reader_a.paused.wait(5)
        live_prices.merge_litellm_prices({NEW_MODEL: new_row})
        reader_a.resume()
        assert stored.wait(5)
        during = billed_read_rate()  # reader B
    finally:
        reader_a.resume()
        release.set()
        reader_a.reader.join(5)
    old_row.overlap = None
    assert not reader_a.reader.is_alive()
    assert not isinstance(reader_a.results[0], Exception), reader_a.results

    after = billed_read_rate()
    clear_all_caches()
    refreshed = billed_read_rate()
    assert refreshed != pytest.approx(retired_rate)
    assert after == pytest.approx(refreshed)
    if during != pytest.approx(retired_rate):
        pytest.skip("this LiteLLM did not serve reader B the old model info")


def test_a_billing_rate_read_while_a_refresh_publishes_is_not_kept(monkeypatch, isolated_catalog):
    """A billing rate resolved before a refresh's last cache clear is not memoised.

    Reader A reads the old row inside LiteLLM's memoised model-info build and
    holds; the refresh binds the new table and holds before advancing the
    generation. A then stores the old info in LiteLLM's cache and finishes
    while its generation is still current. The generation advances and the
    refresh holds again before its final cache clear. Reader B resolves
    billing rates there, is served A's entry, and holds before memoising it
    until the refresh has finished. Later lookups must get the refreshed rate.
    A LiteLLM without that model-info cache has nothing to go stale.
    """
    from headroom.pricing import litellm_pricing
    from headroom.pricing.counterfactual import resolve_rates
    from headroom.pricing.litellm_pricing import call_litellm, invalidate_litellm_lookup_caches

    retired_rate = 9e-06
    old_row = _PausingRow({**NEW_ROW, "cache_read_input_token_cost": retired_rate})
    _add_old_row(old_row)

    def billed_read_rate() -> float:
        rates = resolve_rates(NEW_MODEL, for_billing=True)
        assert rates is not None
        return rates.read

    def clear_all_caches() -> None:
        invalidate_litellm_lookup_caches()
        live_prices._clear_price_caches()

    assert billed_read_rate() == pytest.approx(retired_rate)  # dry run counts the reads
    if not old_row.reads:
        pytest.skip("this LiteLLM has no _cached_get_model_info to go stale")
    old_row.pause_at, old_row.reads = old_row.reads, 0
    clear_all_caches()

    new_row = {k: v for k, v in NEW_ROW.items() if k != "cache_read_input_token_cost"}
    reader_a = _Overlap(
        lambda: call_litellm(
            litellm.cost_per_token, model=NEW_MODEL, prompt_tokens=1, completion_tokens=0
        )
    )
    old_row.overlap = reader_a
    refresh = _Overlap(lambda: live_prices.merge_litellm_prices({NEW_MODEL: new_row}))
    reader_b = _Overlap(billed_read_rate)
    # The refresh holds before advancing the generation and before its final
    # cache clear (add_known_models precedes it); B holds before memoising.
    at_advance, go_advance = threading.Event(), threading.Event()
    at_final_clear, go_final_clear = threading.Event(), threading.Event()
    advance = litellm_pricing.advance_price_table_generation
    add_known_models = litellm.add_known_models
    resolve = resolve_rates._fn

    def hold_then_advance() -> None:
        at_advance.set()
        go_advance.wait(5)
        advance()

    def hold_then_add(models) -> None:
        at_final_clear.set()
        go_final_clear.wait(5)
        add_known_models(models)

    def resolve_then_hold(*args, **kwargs):
        rates = resolve(*args, **kwargs)
        reader_b.pause_here()
        return rates

    monkeypatch.setattr(litellm_pricing, "advance_price_table_generation", hold_then_advance)
    monkeypatch.setattr(litellm, "add_known_models", hold_then_add)
    monkeypatch.setattr(resolve_rates, "_fn", resolve_then_hold)
    readers = (reader_a, refresh, reader_b)
    try:
        reader_a.reader.start()
        assert reader_a.paused.wait(5)  # A has read the old row
        refresh.reader.start()
        assert at_advance.wait(5)
        reader_a.resume()  # A stores the old info and finishes
        reader_a.reader.join(5)
        assert not reader_a.reader.is_alive()
        go_advance.set()
        assert at_final_clear.wait(5)
        reader_b.reader.start()
        assert reader_b.paused.wait(5)  # B resolved, not yet memoised
        go_final_clear.set()
        refresh.reader.join(5)
        assert not refresh.reader.is_alive()
    finally:
        go_advance.set()
        go_final_clear.set()
        for overlap in readers:
            overlap.resume()
        for overlap in readers:
            if overlap.reader.ident is not None:
                overlap.reader.join(5)
    old_row.overlap = None
    assert not any(overlap.reader.is_alive() for overlap in readers)
    assert not any(isinstance(r, Exception) for o in readers for r in o.results)

    after = billed_read_rate()
    clear_all_caches()
    refreshed = billed_read_rate()
    assert refreshed != pytest.approx(retired_rate)
    assert after == pytest.approx(refreshed)


def test_a_refresh_does_not_break_a_lookup_iterating_the_table(isolated_catalog):
    """A refresh landing while LiteLLM iterates the table leaves that lookup priced.

    LiteLLM 1.101 resolves a mixed-case name by rebuilding a lowercase index
    that iterates ``litellm.model_cost``; growing that dict in place, even in
    one ``dict.update``, failed the iteration and the model read as unmapped.
    The rebuild then stores an index of the replaced table, which Headroom's
    lookups do not use. A key whose ``lower()`` blocks pauses the rebuild;
    LiteLLM versions that index the table natively never call it, and have no
    such overlap.
    """
    from headroom.pricing.litellm_pricing import get_model_pricing, resolve_litellm_model

    overlap = _Overlap(lambda: _input_rate("GPT-4O", "openai"))

    class PausingKey(str):
        def lower(self) -> str:
            overlap.pause_here()
            return str(self).lower()

    litellm.model_cost[PausingKey("headroom-test-pause")] = {"input_cost_per_token": 0.0}
    litellm.utils._invalidate_model_cost_lowercase_map()

    if not overlap.refresh_during_read({NEW_MODEL: NEW_ROW}):
        assert not isinstance(overlap.results[0], Exception), overlap.results
        pytest.skip("this LiteLLM does not rebuild its name index from the table in Python")
    assert overlap.results == [pytest.approx(2.5e-06)]
    assert resolve_litellm_model(NEW_MODEL.upper()) == NEW_MODEL
    pricing = get_model_pricing(NEW_MODEL.upper())
    assert pricing is not None
    assert pricing.input_cost_per_1m == pytest.approx(NEW_ROW["input_cost_per_token"] * 1e6)


def test_refresh_keeps_headroom_deepseek_off_peak_rates(monkeypatch, isolated_catalog):
    model, ours = next(iter(_DEEPSEEK_V4_PRICING.items()))
    table = dict(litellm.model_cost)
    for key in (model, f"deepseek/{model}"):
        table[key] = {**table.get(key, {}), "input_cost_per_token": 1.0}  # upstream peak
    _serve(monkeypatch, table)

    live_prices.refresh_litellm_prices()

    for key in (model, f"deepseek/{model}"):
        assert litellm.model_cost[key]["input_cost_per_token"] == ours["input_cost_per_token"]


def test_deepseek_off_peak_rates_survive_a_litellm_reload_after_a_refresh(
    monkeypatch, isolated_catalog
):
    """litellm >= 1.113 swaps in its own table later; it must replay our DeepSeek rows."""
    from litellm import utils as litellm_utils

    reapply = getattr(litellm_utils, "reapply_runtime_model_cost_registrations", None)
    if not callable(reapply):
        pytest.skip("this litellm does not replay registrations over a reloaded table")
    model, ours = next(iter(_DEEPSEEK_V4_PRICING.items()))
    keys = (model, f"deepseek/{model}")
    peak = dict(litellm.model_cost)
    for key in keys:
        peak[key] = {**peak.get(key, {}), "input_cost_per_token": 1.0}
    _serve(monkeypatch, peak)
    live_prices.refresh_litellm_prices()

    litellm.model_cost = dict(peak)  # LiteLLM's background reload adopts its table
    reapply()

    for key in keys:
        assert litellm.model_cost[key]["input_cost_per_token"] == ours["input_cost_per_token"]


def test_refresh_drops_a_rate_upstream_retired(monkeypatch, isolated_catalog):
    retired = "input_cost_per_token_above_200k_tokens"
    litellm.model_cost[NEW_MODEL] = {**NEW_ROW, retired: 8e-06}
    table = dict(litellm.model_cost)
    table[NEW_MODEL] = NEW_ROW
    _serve(monkeypatch, table)

    live_prices.refresh_litellm_prices()

    assert retired not in litellm.model_cost[NEW_MODEL]


def test_refresh_keeps_pricing_a_model_upstream_moved_to_tiered_rates(
    monkeypatch, isolated_catalog
):
    """A row upstream now prices only by tier still has a price, and LiteLLM bills it by tier."""
    from headroom.pricing.counterfactual import resolve_rates

    model = "dashscope/headroom-test-tiered"
    chat = {"litellm_provider": "dashscope", "mode": "chat"}
    low = {
        "input_cost_per_token": 4e-07,
        "output_cost_per_token": 1.2e-06,
        "cache_read_input_token_cost": 8e-08,
    }
    high = {"input_cost_per_token": 1.2e-06, "output_cost_per_token": 3.6e-06}
    litellm.model_cost[model] = {
        **chat,
        "input_cost_per_token": 9e-07,
        "output_cost_per_token": 2e-06,
    }
    table = dict(litellm.model_cost)
    tiers = [{**high, "range": [256_000, 1_000_000]}, {**low, "range": [0, 256_000]}]
    table[model] = {**chat, "tiered_pricing": tiers}
    _serve(monkeypatch, table)

    live_prices.refresh_litellm_prices()

    rates = resolve_rates(model)
    assert rates is not None
    assert (rates.uncached, rates.read) == (pytest.approx(4e-07), pytest.approx(8e-08))
    long_prompt, _ = litellm.cost_per_token(model=model, prompt_tokens=300_000)
    assert long_prompt == pytest.approx(300_000 * 1.2e-06)


@pytest.mark.parametrize("provider_name", ["AnthropicProvider", "OpenAIProvider"])
def test_refresh_replaces_a_guessed_context_window_but_not_a_configured_one(
    isolated_catalog, provider_name
):
    from headroom import providers

    configured = "claude-headroom-test-configured"
    provider = getattr(providers, provider_name)(context_limits={configured: 64_000})
    assert provider.get_context_limit(NEW_MODEL) != 640_000

    row = {**NEW_ROW, "max_input_tokens": 640_000}
    live_prices.merge_litellm_prices({NEW_MODEL: row, configured: row})

    assert provider.get_context_limit(NEW_MODEL) == 640_000
    assert provider.get_context_limit(configured) == 64_000


def test_refresh_prices_an_alias_at_its_target_rate(monkeypatch, isolated_catalog):
    alias = "claude-headroom-test-latest"
    table = dict(litellm.model_cost)
    table[NEW_MODEL] = NEW_ROW
    table[alias] = {"alias_of": NEW_MODEL}
    _serve(monkeypatch, table)

    live_prices.refresh_litellm_prices()

    assert litellm.model_cost[alias]["cache_read_input_token_cost"] == 2e-07
    assert "alias_of" not in litellm.model_cost[alias]


def test_a_deepseek_alias_takes_headroom_off_peak_rate(monkeypatch, isolated_catalog):
    model, ours = next(iter(_DEEPSEEK_V4_PRICING.items()))
    target = f"deepseek/{model}"
    alias = "deepseek/deepseek-headroom-test-latest"
    table = dict(litellm.model_cost)
    table[target] = {**table.get(target, {}), "input_cost_per_token": 1.0}  # upstream peak
    table[alias] = {"alias_of": target}
    _serve(monkeypatch, table)

    live_prices.refresh_litellm_prices()

    for field in ("input_cost_per_token", "output_cost_per_token"):
        assert litellm.model_cost[alias][field] == litellm.model_cost[target][field]
    assert litellm.model_cost[alias]["input_cost_per_token"] == ours["input_cost_per_token"]


MINIMAX_BARE, MINIMAX_PREFIXED = "MiniMax-M3", "minimax/MiniMax-M3"


@pytest.fixture
def minimax_prefixed_only(monkeypatch, isolated_catalog):
    """Startup on a table listing MiniMax-M3 only under ``minimax/`` at $0.60/M input."""
    from headroom.pricing import litellm_pricing

    monkeypatch.setattr(litellm_pricing, "_mirrored_bare_rows", set())
    litellm.model_cost.pop(MINIMAX_BARE, None)
    litellm.model_cost[MINIMAX_PREFIXED] = {**NEW_ROW, "input_cost_per_token": 6e-07}


def _refresh_minimax_prefixed_to_1_20(monkeypatch):
    table = {k: v for k, v in litellm.model_cost.items() if k != MINIMAX_BARE}
    table[MINIMAX_PREFIXED] = {**NEW_ROW, "input_cost_per_token": 1.2e-06}
    _serve(monkeypatch, table)
    live_prices.refresh_litellm_prices()


def test_a_bare_row_headroom_made_follows_its_refreshed_prefixed_row(
    monkeypatch, minimax_prefixed_only
):
    from headroom.pricing.litellm_pricing import _register_minimax_pricing, get_model_pricing

    _register_minimax_pricing()
    _refresh_minimax_prefixed_to_1_20(monkeypatch)

    for name in (MINIMAX_BARE, MINIMAX_PREFIXED):
        assert get_model_pricing(name).input_cost_per_1m == pytest.approx(1.20)


def test_a_bare_row_litellm_supplied_keeps_its_own_rate(monkeypatch, minimax_prefixed_only):
    from headroom.pricing.litellm_pricing import _register_minimax_pricing, get_model_pricing

    litellm.model_cost[MINIMAX_BARE] = {**NEW_ROW, "input_cost_per_token": 9e-07}
    _register_minimax_pricing()
    _refresh_minimax_prefixed_to_1_20(monkeypatch)

    assert get_model_pricing(MINIMAX_BARE).input_cost_per_1m == pytest.approx(0.90)
    assert get_model_pricing(MINIMAX_PREFIXED).input_cost_per_1m == pytest.approx(1.20)


def test_a_bare_row_a_refresh_supplies_stops_following_its_prefixed_row(
    monkeypatch, minimax_prefixed_only
):
    """Headroom's copy at $0.60/M is replaced by upstream's own $0.90/M bare row, for good."""
    from headroom.pricing.litellm_pricing import _register_minimax_pricing, get_model_pricing

    _register_minimax_pricing()
    table = dict(litellm.model_cost)
    table[MINIMAX_BARE] = {**NEW_ROW, "input_cost_per_token": 9e-07}
    _serve(monkeypatch, table)
    live_prices.refresh_litellm_prices()
    _refresh_minimax_prefixed_to_1_20(monkeypatch)

    assert get_model_pricing(MINIMAX_BARE).input_cost_per_1m == pytest.approx(0.90)
    assert get_model_pricing(MINIMAX_PREFIXED).input_cost_per_1m == pytest.approx(1.20)


def test_cancelling_the_refresh_does_not_wait_for_a_stuck_download(monkeypatch):
    monkeypatch.setenv("HEADROOM_PRICE_REFRESH", "on")
    monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
    started, release = threading.Event(), threading.Event()

    def stuck_refresh():
        started.set()
        release.wait(30)

    monkeypatch.setattr(live_prices, "refresh_litellm_prices", stuck_refresh)

    async def run_and_cancel():
        task = asyncio.create_task(live_prices.refresh_periodically())
        await asyncio.to_thread(started.wait, 5)
        task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=1)

    try:
        asyncio.run(run_and_cancel())
        workers = [t for t in threading.enumerate() if t.name == "headroom-price-refresh"]
        assert workers and all(t.daemon for t in workers)  # abandoned at exit, never joined
    finally:
        release.set()


def test_a_truncated_download_keeps_the_bundled_table(monkeypatch, isolated_catalog):
    _serve(monkeypatch, {NEW_MODEL: NEW_ROW})

    assert live_prices.refresh_litellm_prices() is None
    assert NEW_MODEL not in litellm.model_cost


def test_a_truncated_body_keeps_the_bundled_table(monkeypatch, isolated_catalog):
    def fake_urlopen(request, timeout=None, context=None):
        raise http.client.IncompleteRead(b"{")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    assert live_prices.refresh_litellm_prices() is None


def test_offline_never_fetches(monkeypatch):
    monkeypatch.setenv("HEADROOM_OFFLINE", "1")
    monkeypatch.delenv("HEADROOM_PRICE_REFRESH", raising=False)
    calls = _serve(monkeypatch, {})

    assert not live_prices.is_price_refresh_enabled()
    assert live_prices.refresh_litellm_prices() is None
    assert calls == []


# --- Existing deployments price exactly as before until an operator opts in ---


@pytest.mark.parametrize(
    ("value", "enabled"),
    [
        (None, False),
        ("", False),
        ("off", False),
        ("0", False),
        ("maybe", False),
        ("on", True),
        ("1", True),
        ("TRUE", True),
        (" yes ", True),
    ],
)
def test_the_refresh_runs_only_when_opted_in(monkeypatch, value, enabled):
    monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
    if value is None:
        monkeypatch.delenv("HEADROOM_PRICE_REFRESH", raising=False)
    else:
        monkeypatch.setenv("HEADROOM_PRICE_REFRESH", value)

    assert live_prices.is_price_refresh_enabled() is enabled


def test_a_litellm_that_cannot_keep_registered_prices_is_never_refreshed(monkeypatch):
    """Older releases keep no record of register_model, so a refresh would undo negotiated prices."""
    from headroom.pricing import litellm_pricing

    monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
    monkeypatch.setenv("HEADROOM_PRICE_REFRESH", "on")
    monkeypatch.setattr(litellm_pricing, "litellm_catalog_install", lambda: None)
    calls = _serve(monkeypatch, {})

    asyncio.run(live_prices.refresh_periodically())

    assert calls == []


def test_offline_overrides_an_opt_in(monkeypatch):
    monkeypatch.setenv("HEADROOM_PRICE_REFRESH", "on")
    monkeypatch.setenv("HEADROOM_OFFLINE", "1")

    assert not live_prices.is_price_refresh_enabled()


def test_a_proxy_that_did_not_opt_in_never_fetches(monkeypatch):
    monkeypatch.delenv("HEADROOM_PRICE_REFRESH", raising=False)
    monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
    calls = _serve(monkeypatch, {})

    asyncio.run(asyncio.wait_for(live_prices.refresh_periodically(interval=0.01), timeout=5))

    assert calls == []


@pytest.mark.parametrize(
    "name", ["GPT-4o", "Gpt-4O-Mini", "Claude-Sonnet-4-5", "DeepSeek-Flash", "Gemini-2.5-Pro"]
)
def test_before_any_refresh_a_mixed_case_name_prices_as_it_always_did(
    monkeypatch, isolated_catalog, name
):
    """Without a refresh, Headroom matches catalog keys exactly, as it did before live prices."""
    import headroom.price_table_generation as generation
    from headroom.pricing.litellm_pricing import get_model_pricing

    monkeypatch.setattr(generation, "_generation", 0)
    live_prices._clear_price_caches()
    assert name not in litellm.model_cost and name.lower() in litellm.model_cost

    assert get_model_pricing(name) is None


# --- One mechanism owns the table: litellm's register_model record ---

NEGOTIATED = "headroom-test-negotiated-model"


@pytest.mark.parametrize("upstream_lists_it", [True, False])
def test_an_operator_registered_price_survives_a_refresh(
    monkeypatch, isolated_catalog, upstream_lists_it
):
    """A price set with litellm.register_model stands, as it does over litellm's own reload."""
    litellm.register_model({NEGOTIATED: {**NEW_ROW, "input_cost_per_token": 1e-06}})
    table = dict(litellm.model_cost)
    table[NEW_MODEL] = NEW_ROW  # something changed, so the refresh publishes
    if upstream_lists_it:
        table[NEGOTIATED] = NEW_ROW
    else:
        table.pop(NEGOTIATED, None)
    _serve(monkeypatch, table)

    live_prices.refresh_litellm_prices()

    assert litellm.model_cost[NEGOTIATED]["input_cost_per_token"] == 1e-06
    assert litellm.model_cost[NEW_MODEL]["input_cost_per_token"] == NEW_ROW["input_cost_per_token"]


def test_a_negotiated_price_covers_the_models_aliases_across_refreshes(
    monkeypatch, isolated_catalog
):
    """Registered at $9/M, listed upstream at $4/M: the model and its alias both stay at $9/M."""
    from headroom.pricing.litellm_pricing import get_model_pricing

    model, alias = "headroom-test-negotiated-target", "headroom-test-negotiated-latest"
    listed = {**NEW_ROW, "input_cost_per_token": 4e-06}
    litellm.register_model({model: {**listed, "input_cost_per_token": 9e-06}})
    table = {**litellm.model_cost, model: listed, alias: {"alias_of": model}}
    _serve(monkeypatch, table)

    for _ in range(2):  # the daily refresh runs again on the table it published
        live_prices.refresh_litellm_prices()
        for name in (model, alias):
            assert get_model_pricing(name).input_cost_per_1m == pytest.approx(9.0)


def test_requests_priced_while_a_refresh_is_installed_pay_the_registered_rate(
    monkeypatch, isolated_catalog
):
    """LiteLLM binds the new table before it replays registrations; the budget books neither early."""
    from headroom.proxy.cost import CostTracker

    prefix = "claude-headroom-test-"
    held, alias = f"{prefix}held", f"{prefix}held-latest"
    split, once_alias = f"{prefix}split", f"{prefix}split-latest"
    ordered, ordered_alias = f"{prefix}ordered", f"{prefix}ordered-latest"
    off_peak, landed = f"{prefix}off-peak", f"{prefix}landed"
    deepseek = "deepseek-flash"

    def listed(rate: float, **extra) -> dict:
        return {**NEW_ROW, "input_cost_per_token": rate, **extra}

    all_day = {
        "input_cost_per_token": 2e-06,
        "windows": [{"hours_utc": "00:00-00:00", "weekdays": [1, 2, 3, 4, 5, 6, 7]}],
    }
    live_prices.merge_litellm_prices(
        {
            held: listed(4e-06),
            alias: {"alias_of": held},
            split: listed(4e-06),
            once_alias: {"alias_of": split},
            ordered: listed(4e-06),
            ordered_alias: {"alias_of": ordered},
            off_peak: listed(4e-06, off_peak_pricing=all_day),
            landed: listed(4e-06),
        }
    )
    for name, price in (
        (held, {"input_cost_per_token": 9e-06}),
        (split, {"input_cost_per_token": 1.5e-07}),
        (ordered_alias, {"input_cost_per_token": 2e-06}),
        (ordered, {"input_cost_per_token": 3e-06}),  # the later registration wins
        (off_peak, {"off_peak_pricing": {"input_cost_per_token": 1e-06}}),
        # Lands on the bare row until upstream lists the prefixed name itself.
        (f"anthropic/{landed}", {"input_cost_per_token": 9e-06, "litellm_provider": "anthropic"}),
    ):
        litellm.register_model({name: price})
    fetched = {
        held: listed(5e-06),
        alias: {"alias_of": held},
        split: listed(3e-07),
        once_alias: listed(6e-06),
        ordered: listed(5e-06),
        ordered_alias: {"alias_of": ordered},
        off_peak: listed(5e-06, off_peak_pricing=all_day),
        landed: listed(4e-06),
        f"anthropic/{landed}": listed(5e-06),
    }
    for key in (deepseek, f"deepseek/{deepseek}"):
        fetched[key] = {**litellm.model_cost[key], "input_cost_per_token": 3e-07}
        fetched[key].pop("off_peak_pricing", None)  # peak hours, whenever the test runs

    expected = {
        held: 9.0,
        alias: 9.0,
        split: 0.15,
        ordered: 3.0,
        ordered_alias: 3.0,
        off_peak: 1.0,
        f"anthropic/{landed}": 9.0,
        deepseek: 0.15,
    }
    booked: dict[str, float] = {}

    def book() -> None:
        for name in expected:
            tracker = CostTracker()
            tracker.record_tokens(name, 0, 1_000_000, uncached_tokens=1_000_000)
            booked[name] = tracker.get_period_cost()

    request = threading.Thread(target=book, daemon=True)
    install_known_models = litellm.install_known_models

    def request_arrives_then_install(table) -> None:
        request.start()
        request.join(0.5)  # it finishes here if nothing holds it off
        install_known_models(table)

    with monkeypatch.context() as patched:
        patched.setattr(litellm, "install_known_models", request_arrives_then_install)
        live_prices.merge_litellm_prices(fetched)
    request.join(10)

    assert not request.is_alive()
    assert booked == pytest.approx(expected)
    # The row the registration landed on before is public again. (LiteLLM itself
    # prices the bare name from the prefixed row, so its table is what shows it.)
    assert litellm.model_cost[landed]["input_cost_per_token"] == 4e-06


def test_a_late_import_time_fetch_does_not_replace_a_refreshed_table(monkeypatch, isolated_catalog):
    """LiteLLM discards its own startup download once a newer table was installed."""
    source = litellm.litellm_core_utils.get_model_cost_map
    monkeypatch.delenv("LITELLM_LOCAL_MODEL_COST_MAP", raising=False)
    kept = "claude-headroom-test-kept"
    litellm.model_cost[kept] = NEW_ROW  # bundled, and no longer listed upstream
    upstream = {k: v for k, v in litellm.model_cost.items() if k != kept}
    requested, release = threading.Event(), threading.Event()

    class Slow(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requested.set()
            release.wait(10)
            body = json.dumps(upstream).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    before = set(threading.enumerate())
    try:
        source.load_model_cost_map_for_import(f"http://127.0.0.1:{server.server_port}/prices.json")
        (startup_fetch,) = [
            t
            for t in set(threading.enumerate()) - before
            if t.name.startswith("litellm-model-cost")
        ]
        assert requested.wait(10)
        live_prices.merge_litellm_prices({**upstream, NEW_MODEL: NEW_ROW})
        release.set()
        startup_fetch.join(10)
        assert not startup_fetch.is_alive()
    finally:
        release.set()
        server.shutdown()
        server.server_close()

    assert {kept, NEW_MODEL} <= litellm.model_cost.keys()


def test_a_partial_off_peak_registration_takes_refreshed_public_windows(isolated_catalog):
    """Only the registered part of a nested block outlives a refresh, as in LiteLLM's replay."""
    model = "claude-headroom-test-off-peak"

    def listed(output: float, hours: str) -> dict:
        windows = [{"hours_utc": hours, "weekdays": [1, 2, 3, 4, 5, 6, 7]}]
        block = {"input_cost_per_token": 2e-06, "output_cost_per_token": output, "windows": windows}
        return {**NEW_ROW, "off_peak_pricing": block}

    live_prices.merge_litellm_prices({model: listed(1e-05, "00:00-06:00")})
    litellm.register_model({model: {"off_peak_pricing": {"input_cost_per_token": 1e-06}}})
    refreshed = listed(8e-06, "01:00-05:00")
    live_prices.merge_litellm_prices({model: refreshed})

    expected = {**refreshed["off_peak_pricing"], "input_cost_per_token": 1e-06}
    assert litellm.model_cost[model]["off_peak_pricing"] == expected


@pytest.mark.parametrize("order", ["refresh_then_reload", "reload_then_refresh", "refresh_twice"])
def test_deepseek_and_minimax_ownership_in_any_reload_order(
    monkeypatch, minimax_prefixed_only, order
):
    """DeepSeek off-peak rows persist; the MiniMax bare row follows its prefixed row."""
    from headroom.pricing.litellm_pricing import _register_minimax_pricing, get_model_pricing

    install = _install_or_skip()
    _register_minimax_pricing()
    model, ours = next(iter(_DEEPSEEK_V4_PRICING.items()))
    upstream = {k: v for k, v in litellm.model_cost.items() if k != MINIMAX_BARE}
    upstream[MINIMAX_PREFIXED] = {**NEW_ROW, "input_cost_per_token": 1.2e-06}
    for key in (model, f"deepseek/{model}"):
        upstream[key] = {**upstream.get(key, {}), "input_cost_per_token": 1.0}  # peak
    _serve(monkeypatch, upstream)

    def litellm_reload():
        install(json.dumps(upstream).encode())
        live_prices._clear_price_caches()

    steps = {
        "refresh_then_reload": (live_prices.refresh_litellm_prices, litellm_reload),
        "reload_then_refresh": (litellm_reload, live_prices.refresh_litellm_prices),
        "refresh_twice": (live_prices.refresh_litellm_prices, live_prices.refresh_litellm_prices),
    }[order]
    for step in steps:
        step()

    for key in (model, f"deepseek/{model}"):
        assert litellm.model_cost[key]["input_cost_per_token"] == ours["input_cost_per_token"]
    for name in (MINIMAX_BARE, MINIMAX_PREFIXED):  # bare: own row or the prefixed one
        assert get_model_pricing(name).input_cost_per_1m == pytest.approx(1.20)
