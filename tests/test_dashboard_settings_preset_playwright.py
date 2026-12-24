"""The settings page saves only what the operator changed, judged against what it showed.

A preset (or the coding profile) can make a field's effective value differ from
its built-in default with nothing stored. Unchecking it must be saved, and
leaving it untouched must not freeze the preset's value into settings.json.
"""

from __future__ import annotations

import json
from urllib.parse import urlsplit

import pytest

from tests import test_dashboard_settings_select_playwright as select_page

playwright = pytest.importorskip("playwright.sync_api")


def _bool_field(key: str, label: str) -> dict:
    return {**select_page._enum_field(key, label, [], "x"), "type": "bool", "default": False}


_SCHEMA = {
    **select_page._SCHEMA,
    "fields": [
        select_page._SCHEMA["fields"][0],
        _bool_field("disable_kompress", "Disable Kompress"),
    ],
    # The preset set disable_kompress; nothing is stored.
    "values": {"mode": "cache", "disable_kompress": True},
}


def _payload(page) -> dict:  # type: ignore[no-untyped-def]
    return page.evaluate("() => Alpine.$data(document.body).editableValues()")


@pytest.fixture
def page(monkeypatch):  # type: ignore[no-untyped-def]
    monkeypatch.setattr(select_page, "_SCHEMA", _SCHEMA)
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        select_page._open_settings(page)
        yield page
        browser.close()


def test_unchecking_a_preset_value_is_saved(page) -> None:  # type: ignore[no-untyped-def]
    checkbox = page.locator("label", has_text="Disable Kompress").locator("input[type=checkbox]")
    playwright.expect(checkbox).to_be_checked()
    checkbox.uncheck()
    assert _payload(page) == {"disable_kompress": False}


def test_an_untouched_preset_value_is_not_saved(page) -> None:  # type: ignore[no-untyped-def]
    select_page._select_for(page, "Proxy mode").select_option("token")
    assert _payload(page) == {"mode": "token"}


def test_save_then_apply_sends_the_rechecked_value(page) -> None:  # type: ignore[no-untyped-def]
    # Save advances the baseline: re-checking after a saved uncheck must be sent,
    # or the stored false override survives Apply & Restart.
    posted: list[tuple[str, dict]] = []

    def record(route) -> None:  # type: ignore[no-untyped-def]
        path = urlsplit(route.request.url).path
        posted.append((path, json.loads(route.request.post_data or "{}")["values"]))
        body = {"changed_keys": ["disable_kompress"], "mode": "manual"}
        route.fulfill(status=200, content_type="application/json", body=json.dumps(body))

    page.route("**/settings", record)
    page.route("**/settings/apply", record)
    checkbox = page.locator("label", has_text="Disable Kompress").locator("input[type=checkbox]")
    checkbox.uncheck()
    page.get_by_role("button", name="Save", exact=True).click()
    playwright.expect(page.get_by_text("Saved.", exact=True)).to_be_visible()
    checkbox.check()
    page.get_by_role("button", name="Apply & Restart").click()
    page.wait_for_function("() => !Alpine.$data(document.body).busy")
    assert posted == [
        ("/settings", {"disable_kompress": False}),
        ("/settings/apply", {"disable_kompress": True}),
    ]
