"""Model names with a shared prefix must stay distinguishable in the savings table."""

from __future__ import annotations

import pytest

from tests.test_dashboard_cache_ttl_playwright import (
    _install_dashboard_routes,
    _sample_stats,
    expect,
    sync_playwright,
)


@pytest.mark.parametrize("width", [390, 1280])
def test_model_labels_preserve_distinguishing_suffixes(width: int) -> None:
    names = ["example-report-model-fast", "example-report-model-accurate"]
    stats = _sample_stats()
    stats["cost"]["per_model"] = {
        f"bedrock/us.anthropic.{name}-20260402": {
            "requests": 1,
            "tokens_saved": 10,
            "tokens_sent": 90,
            "reduction_pct": 10.0,
        }
        for name in names
    }

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": 900})
        _install_dashboard_routes(page, stats)
        page.goto("http://headroom.local/dashboard", wait_until="load")
        for name, model in zip(names, stats["cost"]["per_model"], strict=True):
            label = page.get_by_text(name, exact=True)
            expect(label).to_be_visible()
            expect(label).to_have_attribute("title", model)
            assert label.evaluate(
                "(el) => el.scrollWidth <= el.clientWidth && "
                "el.getBoundingClientRect().right <= el.closest('td').getBoundingClientRect().right"
            )
        browser.close()
