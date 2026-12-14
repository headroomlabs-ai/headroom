"""Saving and clearing the same field in one visit actually clears it.

Two failures this pins down, both caused by diffing edits against a baseline the
form never updated:

* Save a field, clear it, save again without reloading. The form still believed
  the pre-save (empty) value was on disk, so ``editableValues`` sent ``{}`` and
  the key survived -- the restart applied the value the operator had just
  cleared.
* Clear a stored field, save, and reopen before restarting. The running value
  was rendered back into the box and, being different from the baseline, was
  posted on the next save of anything else, undoing the clear.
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


def _field(
    key: str, label: str, type_: str, default, value, stored, pending_clear: bool = False
) -> dict:
    return {
        "key": key,
        "env": f"HEADROOM_{key.upper()}",
        "label": label,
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
        "value": value,
        "stored": stored,
        "pending_clear": pending_clear,
    }


class _Store:
    """A stand-in for settings.json plus the seeded environment value."""

    def __init__(self, allowed=None, running_timeout=8.0):
        self.allowed = allowed
        self.running_timeout = running_timeout  # what the proxy still runs
        self.timeout = None  # what is stored (None: a pending clear)
        self.posts: list[dict] = []

    def schema(self) -> dict:
        fields = [
            _field(
                "allowed_base_urls",
                "Allowed Base Urls",
                "host-list",
                None,
                self.allowed,
                self.allowed,
            ),
            _field(
                "upstream_resolve_timeout_s",
                "Timeout Seconds",
                "float",
                None,
                self.running_timeout,
                self.timeout,
                # A clear is pending whenever the file is empty but the process
                # still runs a value: the proxy has not restarted yet.
                pending_clear=self.timeout is None,
            ),
        ]
        return {
            "groups": ["Endpoints"],
            "fields": fields,
            "values": {f["key"]: f["value"] for f in fields},
            "needs_restart_keys": [f["key"] for f in fields],
            "supervised": False,
        }

    def apply(self, body: dict) -> list[str]:
        values = (body or {}).get("values") or {}
        self.posts.append(values)
        changed = []
        for key, value in values.items():
            setattr(
                self,
                {"allowed_base_urls": "allowed", "upstream_resolve_timeout_s": "timeout"}[key],
                value,
            )
            changed.append(key)
        return changed


def _open_settings(page: Page, store: _Store) -> None:  # type: ignore[valid-type]
    settings_html = get_settings_html()

    def handler(route) -> None:  # type: ignore[no-untyped-def]
        path = urlsplit(route.request.url).path
        if path == "/settings/ui":
            route.fulfill(status=200, content_type="text/html", body=settings_html)
            return
        if _fulfill_static_asset(route, path):
            return
        if path == "/settings/schema":
            route.fulfill(
                status=200, content_type="application/json", body=json.dumps(store.schema())
            )
            return
        if path == "/settings":
            changed = store.apply(json.loads(route.request.post_data or "{}"))
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {"ok": True, "needs_restart": bool(changed), "changed_keys": changed}
                ),
            )
            return
        route.fulfill(status=404, body="")

    page.route("**/*", handler)
    page.goto("http://headroom.local/settings/ui")
    page.wait_for_load_state("networkidle")


def _input_for(page: Page, label: str):  # type: ignore[no-untyped-def,valid-type]
    return page.locator("label", has_text=label).locator("input")


def _save(page: Page, store: _Store, expected_posts: int) -> None:  # type: ignore[valid-type]
    page.get_by_role("button", name="Save", exact=True).click()
    # Wait for the whole save, not just the request: the form re-reads its
    # schema afterwards, and typing into a field while that is in flight gets
    # overwritten.
    for _ in range(200):
        if len(store.posts) >= expected_posts and not page.evaluate(
            "() => Alpine.$data(document.body).busy"
        ):
            break
        page.wait_for_timeout(50)
    assert len(store.posts) >= expected_posts, store.posts


def test_saving_then_clearing_in_one_visit_sends_a_null() -> None:
    store = _Store()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        _open_settings(page, store)

        _input_for(page, "Allowed Base Urls").fill("https://gateway.example.org")
        _save(page, store, 1)
        assert store.posts[0] == {"allowed_base_urls": "https://gateway.example.org"}

        # The save must have become the baseline, or this second request is empty
        # and the key the operator just cleared stays on disk.
        _input_for(page, "Allowed Base Urls").fill("")
        _save(page, store, 2)
        assert store.posts[1] == {"allowed_base_urls": None}
        assert store.allowed is None
        browser.close()


def test_reopening_after_a_clear_shows_the_clear_and_writes_nothing_back() -> None:
    # A pending clear: the file no longer holds the timeout, but the running
    # proxy still uses 8s. The box must show the file (empty), not the process.
    store = _Store(running_timeout=8.0)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        _open_settings(page, store)

        expect(_input_for(page, "Timeout Seconds")).to_have_value("")
        assert (
            page.evaluate("() => Object.keys(Alpine.$data(document.body).editableValues())") == []
        )
        browser.close()


def test_re_entering_the_cleared_value_restores_it() -> None:
    # The flip side: after a clear, typing the running value back is a real edit
    # against the file. If the form baselines on the running value instead, the
    # typed number looks unchanged and the restart applies the clear.
    store = _Store(running_timeout=8.0)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        _open_settings(page, store)

        _input_for(page, "Timeout Seconds").fill("8")
        _save(page, store, 1)
        assert store.posts[0] == {"upstream_resolve_timeout_s": 8}
        assert store.timeout == 8
        browser.close()
