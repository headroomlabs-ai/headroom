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
        self.posts: list[dict] = []  # bodies posted to /settings (Save)
        self.apply_posts: list[dict] = []  # bodies posted to /settings/apply
        self.apply_status: int = 200  # a failed apply must not write anything
        self.schema_status: int = 200  # a schema GET can fail after a good write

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

    def apply(self, body: dict, *, via_apply_endpoint: bool = False) -> list[str]:
        values = (body or {}).get("values") or {}
        (self.apply_posts if via_apply_endpoint else self.posts).append(values)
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
            if store.schema_status != 200:
                route.fulfill(status=store.schema_status, body="")
                return
            route.fulfill(
                status=200, content_type="application/json", body=json.dumps(store.schema())
            )
            return
        if path == "/settings/apply":
            if store.apply_status != 200:
                # Nothing is written: the edit has to survive so it can be retried.
                route.fulfill(
                    status=store.apply_status,
                    content_type="application/json",
                    body=json.dumps({"error": "settings store unavailable"}),
                )
                return
            # A supervised (docker) install: the apply persists, then hands back a
            # host command to run. The form must treat what it wrote as the baseline.
            store.apply(json.loads(route.request.post_data or "{}"), via_apply_endpoint=True)
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"mode": "docker", "command": "headroom install restart"}),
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


def _wait_idle(page: Page, count: int, expected: int) -> None:  # type: ignore[valid-type]
    for _ in range(200):
        if count >= expected and not page.evaluate("() => Alpine.$data(document.body).busy"):
            break
        page.wait_for_timeout(50)


def _apply(page: Page, store: _Store, expected: int) -> None:  # type: ignore[valid-type]
    page.get_by_role("button", name="Apply & Restart").click()
    _wait_idle(page, len(store.apply_posts), expected)
    assert len(store.apply_posts) >= expected, store.apply_posts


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


def test_apply_then_clear_before_the_host_command_sends_a_null() -> None:
    # Docker install: Apply & Restart writes the file and hands back a command to
    # run later. Clearing the field before running it must still reach disk.
    store = _Store()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        _open_settings(page, store)

        _input_for(page, "Allowed Base Urls").fill("https://gateway.example.org")
        _apply(page, store, 1)
        assert store.apply_posts[0] == {"allowed_base_urls": "https://gateway.example.org"}
        assert store.allowed == "https://gateway.example.org"

        _input_for(page, "Allowed Base Urls").fill("")
        _save(page, store, 1)
        assert store.posts[0] == {"allowed_base_urls": None}
        assert store.allowed is None
        browser.close()


def test_restoring_the_running_value_after_a_clear_persists_it() -> None:
    # Pending clear on a startup-seeded 8s timeout. Changing it to 5 and back to
    # 8 must persist, even though 8 is what the process still runs.
    store = _Store(running_timeout=8.0)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        _open_settings(page, store)

        expect(_input_for(page, "Timeout Seconds")).to_have_value("")
        _input_for(page, "Timeout Seconds").fill("5")
        _input_for(page, "Timeout Seconds").fill("8")
        _apply(page, store, 1)
        assert store.apply_posts[0] == {"upstream_resolve_timeout_s": 8}
        assert store.timeout == 8
        browser.close()


def test_a_failed_apply_keeps_the_edit_for_a_retry() -> None:
    # A 500 means nothing was written, so the refresh must not run: it would
    # repaint the box with the stored value and the typed value would be gone.
    store = _Store()
    store.apply_status = 500
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        _open_settings(page, store)

        _input_for(page, "Timeout Seconds").fill("8")
        _apply(page, store, 0)
        expect(page.get_by_text("settings store unavailable")).to_be_visible()
        expect(_input_for(page, "Timeout Seconds")).to_have_value("8")
        assert store.timeout is None

        store.apply_status = 200
        _apply(page, store, 1)
        assert store.apply_posts[0] == {"upstream_resolve_timeout_s": 8}
        browser.close()


def test_a_failing_schema_refresh_after_apply_keeps_the_write_as_baseline() -> None:
    # The apply wrote 8; the refresh 503s. Clearing the field must still send null,
    # otherwise 8 stays on disk and the restart applies it.
    store = _Store()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        _open_settings(page, store)

        _input_for(page, "Timeout Seconds").fill("8")
        store.schema_status = 503  # the refresh after the write fails
        _apply(page, store, 1)
        assert store.timeout == 8

        _input_for(page, "Timeout Seconds").fill("")
        _save(page, store, 1)
        assert store.posts[0] == {"upstream_resolve_timeout_s": None}
        assert store.timeout is None
        browser.close()
