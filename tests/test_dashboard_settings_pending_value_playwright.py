"""The settings page edits the *stored* value, not the running one.

Every knob is restart-required, so between a Save and the restart that applies it
``/settings/schema`` reports two values: ``value`` (what the process is running)
and ``stored`` (what the next restart will read). The editor used to seed its
model from ``value``, which meant a second visit showed the pre-save number,
``editableValues`` saw it differ from ``stored``, and saving any unrelated field
posted it back -- silently reverting the pending change so the restart applied
the old one. Guard settings made this easy to hit: a saved
``upstream_resolve_timeout_s`` reverted to the previous timeout.
"""

from __future__ import annotations

import json
from urllib.parse import urlsplit

import pytest

from headroom.dashboard import get_settings_html
from tests.test_dashboard_cache_ttl_playwright import _fulfill_static_asset

playwright = pytest.importorskip("playwright.sync_api")
Page = playwright.Page
expect = playwright.expect
sync_playwright = playwright.sync_playwright


def _field(key: str, type_: str, default, value, stored) -> dict:
    return {
        "key": key,
        "env": f"HEADROOM_{key.upper()}",
        "label": key.replace("_", " ").title(),
        "group": "Endpoints",
        "type": type_,
        "choices": [],
        "default": default,
        "help": "",
        "secret": False,
        "manifest_managed": False,
        "minimum": None,
        "maximum": None,
        "tier": "basic",
        "env_override": False,
        "runtime_override": False,
        # ``value`` is the running timeout, ``stored`` the pending 5s edit.
        "value": value,
        "stored": stored,
    }


# The running value differs from the stored one on purpose: that is the window
# between Save and Apply & Restart.
_SCHEMA = {
    "groups": ["Endpoints"],
    "fields": [
        _field("upstream_resolve_timeout_s", "float", None, 8.0, 5.0),
        _field("target_ratio", "float", 1.0, 0.9, None),
    ],
    "values": {"upstream_resolve_timeout_s": 8.0, "target_ratio": 0.9},
    "needs_restart_keys": ["upstream_resolve_timeout_s", "target_ratio"],
    "supervised": False,
}


def _open_settings(page: Page, schema: dict | None = None) -> None:  # type: ignore[valid-type]
    body = schema if schema is not None else _SCHEMA
    settings_html = get_settings_html()

    def handler(route) -> None:  # type: ignore[no-untyped-def]
        path = urlsplit(route.request.url).path
        if path == "/settings/ui":
            route.fulfill(status=200, content_type="text/html", body=settings_html)
            return
        if _fulfill_static_asset(route, path):
            return
        if path == "/settings/schema":
            route.fulfill(status=200, content_type="application/json", body=json.dumps(body))
            return
        route.fulfill(status=404, body="")

    page.route("**/*", handler)
    page.goto("http://headroom.local/settings/ui")
    page.wait_for_load_state("networkidle")


def _input_for(page: Page, label: str):  # type: ignore[no-untyped-def,valid-type]
    return page.locator("label", has_text=label).locator("input")


def test_editor_shows_the_pending_value_not_the_running_one() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        _open_settings(page)

        expect(_input_for(page, "Upstream Resolve Timeout S")).to_have_value("5")
        # A knob with nothing stored still shows what the process runs.
        expect(_input_for(page, "Target Ratio")).to_have_value("0.9")
        browser.close()


def test_saving_another_field_does_not_revert_the_pending_value() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        _open_settings(page)

        # The untouched guard field is not in the payload, so a save cannot write
        # the running value back over the pending one.
        untouched = page.evaluate("() => Alpine.$data(document.body).editableValues()")
        assert "upstream_resolve_timeout_s" not in untouched

        _input_for(page, "Target Ratio").fill("0.4")
        payload = page.evaluate("() => Alpine.$data(document.body).editableValues()")
        assert payload == {"target_ratio": 0.4}
        browser.close()


def test_a_locked_field_shows_the_effective_value_not_the_stored_one() -> None:
    # An env override wins over the file, so the field is disabled and the value
    # in it is the one the process uses. Showing the stored 0.5 there would claim
    # a value that no restart can apply.
    locked = _field("target_ratio", "float", 1.0, 0.9, 0.5)
    locked["env_override"] = True
    schema = {
        "groups": ["Endpoints"],
        "fields": [locked],
        "values": {"target_ratio": 0.9},
        "needs_restart_keys": ["target_ratio"],
        "supervised": False,
    }
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        _open_settings(page, schema)

        expect(_input_for(page, "Target Ratio")).to_have_value("0.9")
        expect(_input_for(page, "Target Ratio")).to_be_disabled()
        assert (
            page.evaluate("() => Object.keys(Alpine.$data(document.body).editableValues())") == []
        )
        browser.close()
