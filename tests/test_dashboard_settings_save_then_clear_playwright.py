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
    key: str,
    label: str,
    type_: str,
    default,
    value,
    stored,
    pending_clear: bool = False,
    secret: bool = False,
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
        "manifest_managed": False,
        "minimum": None,
        "maximum": None,
        "tier": "basic",
        "env_override": False,
        "runtime_override": False,
        "value": value,
        "stored": stored,
        "pending_clear": pending_clear,
        "secret": secret,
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
        self.apply_mode: str = "docker"  # service | docker | foreground | task
        self.extra_headers: str | None = "Authorization: Bearer sk-test"  # a stored secret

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
            _field(
                "openai_extra_headers",
                "OpenAI Extra Headers",
                "header-map",
                None,
                "••••••••" if self.extra_headers else None,
                "••••••••" if self.extra_headers else None,
                secret=True,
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
                {
                    "allowed_base_urls": "allowed",
                    "upstream_resolve_timeout_s": "timeout",
                    "openai_extra_headers": "extra_headers",
                }[key],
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
            if store.apply_mode == "service":
                route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps({"mode": "service", "restarted": True, "ok": True}),
                )
                return
            if store.apply_mode == "docker":
                route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps({"mode": "docker", "command": "headroom install restart"}),
                )
                return
            # foreground / task-scheduled: the last branch of applyAndRestart.
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {"mode": store.apply_mode, "instruction": "Restart the proxy to apply."}
                ),
            )
            return
        if path == "/health":
            route.fulfill(status=200, content_type="application/json", body='{"ok": true}')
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


_GATE_JS = """
window.__gated = {};  // path substring -> promise the response waits on
(() => {
  const orig = window.fetch;
  window.fetch = async (url, opts) => {
    const response = orig(url, opts);
    for (const [path, gate] of Object.entries(window.__gated)) {
      if (String(url).includes(path)) await gate;
    }
    return response;
  };
})();

window._installGate = (path) => {
  window.__gated[path] = new Promise(r => { window.__release = r; });
};
window._releaseGates = () => {
  window.__release();
  window.__gated = {};
};
"""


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


def test_edits_are_blocked_while_the_post_write_refresh_is_in_flight() -> None:
    # Slow schema GET after a good docker apply. The refresh repaints the inputs
    # from the file, so anything typed while it is in flight would be replaced --
    # and then look unchanged to the next Save. The form locks instead.
    store = _Store()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.add_init_script(_GATE_JS)
        _open_settings(page, store)

        timeout = _input_for(page, "Timeout Seconds")
        timeout.fill("8")
        page.evaluate("() => window._installGate('/settings/schema')")
        page.get_by_role("button", name="Apply & Restart").click()
        expect(timeout).to_be_disabled()

        page.evaluate("() => window._releaseGates()")
        _wait_idle(page, len(store.apply_posts), 1)
        expect(timeout).to_be_enabled()
        expect(timeout).to_have_value("8")

        timeout.fill("")
        _save(page, store, 1)
        assert store.posts[0] == {"upstream_resolve_timeout_s": None}
        assert store.timeout is None
        browser.close()


def _delayed_write_case(*, refresh_status: int) -> None:
    """Type 5 while the 8-second POST is pending, then land the refresh."""
    store = _Store()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.add_init_script(_GATE_JS)
        _open_settings(page, store)

        timeout = _input_for(page, "Timeout Seconds")
        timeout.fill("8")
        page.evaluate("() => window._installGate('/settings')")
        page.get_by_role("button", name="Save", exact=True).click()
        # The write owns the form until it comes back, so the 8 that was sent is
        # still there and the baseline records 8 -- not whatever the box might
        # have been moved to mid-flight.
        expect(timeout).to_be_disabled()
        expect(timeout).to_have_value("8")

        store.schema_status = refresh_status
        page.evaluate("() => window._releaseGates()")
        _wait_idle(page, len(store.posts), 1)
        expect(timeout).to_be_enabled()
        expect(timeout).to_have_value("8")
        assert store.timeout == 8

        timeout.fill("5")
        _save(page, store, 2)
        assert store.posts[1] == {"upstream_resolve_timeout_s": 5}
        browser.close()


def test_an_edit_during_the_pending_write_survives_a_failed_refresh() -> None:
    _delayed_write_case(refresh_status=503)


def test_an_edit_during_the_pending_write_survives_a_good_refresh() -> None:
    _delayed_write_case(refresh_status=200)


def test_controls_stay_locked_through_a_service_restart_poll() -> None:
    # A supervised restart answers 200 and then the proxy is gone: the form polls
    # /health, which is the longest window in the whole flow. It must stay locked
    # for all of it, or an entry typed during the poll is repainted away by the
    # refresh that follows and the next Save never carries it.
    store = _Store()
    store.apply_mode = "service"
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.add_init_script(_GATE_JS)
        _open_settings(page, store)

        timeout = _input_for(page, "Timeout Seconds")
        allowlist = _input_for(page, "Allowed Base Urls")
        timeout.fill("8")
        page.evaluate("() => window._installGate('/health')")
        _apply(page, store, 1)

        expect(allowlist).to_be_disabled()
        expect(timeout).to_be_disabled()

        # A second field cannot be edited while the proxy is still coming back.
        page.evaluate("() => window._releaseGates()")
        _wait_idle(page, len(store.apply_posts), 1)
        expect(allowlist).to_be_enabled()

        allowlist.fill("https://gateway.example.org")
        _save(page, store, 1)
        assert store.posts[0] == {"allowed_base_urls": "https://gateway.example.org"}
        browser.close()


def _clear_button(page: Page):  # type: ignore[no-untyped-def,valid-type]
    return page.get_by_role("button", name="Clear stored value")


def test_clear_stored_value_is_locked_through_the_write_and_refresh() -> None:
    # Clicking Clear during the write, or during the refresh after it, is invisible
    # to the form: the mask comes back with the schema and the clear either never
    # happens or is applied by an unrelated later Save.
    store = _Store()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.add_init_script(_GATE_JS)
        _open_settings(page, store)

        timeout = _input_for(page, "Timeout Seconds")
        headers = _input_for(page, "OpenAI Extra Headers")
        expect(headers).to_have_value("••••••••")

        timeout.fill("8")
        page.evaluate("() => window._installGate('/settings')")
        page.get_by_role("button", name="Save", exact=True).click()
        expect(_clear_button(page)).to_be_disabled()

        store.schema_status = 503
        page.evaluate("() => window._releaseGates()")
        _wait_idle(page, len(store.posts), 1)
        expect(_clear_button(page)).to_be_enabled()
        # Nothing about the headers was sent, and the mask is intact.
        assert store.posts[0] == {"upstream_resolve_timeout_s": 8}
        assert store.extra_headers == "Authorization: Bearer sk-test"
        browser.close()


def test_clear_stored_value_is_locked_during_the_refresh() -> None:
    store = _Store()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.add_init_script(_GATE_JS)
        _open_settings(page, store)

        timeout = _input_for(page, "Timeout Seconds")
        timeout.fill("8")
        page.evaluate("() => window._installGate('/settings/schema')")
        page.get_by_role("button", name="Save", exact=True).click()
        expect(_clear_button(page)).to_be_disabled()

        page.evaluate("() => window._releaseGates()")
        _wait_idle(page, len(store.posts), 1)
        expect(_clear_button(page)).to_be_enabled()

        # The next unrelated Save must not carry a headers clear.
        timeout.fill("5")
        _save(page, store, 2)
        assert store.posts[1] == {"upstream_resolve_timeout_s": 5}
        assert store.extra_headers == "Authorization: Bearer sk-test"
        browser.close()


def test_a_successful_apply_settles_the_clear_so_the_next_save_omits_it() -> None:
    # The clear is sent and persisted by the apply; the next Save of an unrelated
    # field must not repeat the null, or a later change to the secret would be
    # wiped by a stale clear flag.
    store = _Store()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        _open_settings(page, store)

        _clear_button(page).click()
        _apply(page, store, 1)
        assert store.apply_posts[0] == {"openai_extra_headers": None}
        assert store.extra_headers is None

        _input_for(page, "Timeout Seconds").fill("8")
        _save(page, store, 1)
        assert store.posts[0] == {"upstream_resolve_timeout_s": 8}
        browser.close()


def test_a_write_refreshes_fields_another_session_changed() -> None:
    # Session A saves the timeout while session B has already extended the
    # allowlist on disk. The write merges, so the response is 200 -- but the form
    # still shows the old list. Appending to it must not replace B's entry.
    store = _Store(allowed="https://b.example.org")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        _open_settings(page, store)
        expect(_input_for(page, "Allowed Base Urls")).to_have_value("https://b.example.org")

        # Another session appends while this form is open and stale.
        store.allowed = "https://a.example.org,https://b.example.org"

        _input_for(page, "Timeout Seconds").fill("8")
        _save(page, store, 1)
        expect(_input_for(page, "Allowed Base Urls")).to_have_value(
            "https://a.example.org,https://b.example.org"
        )

        _input_for(page, "Allowed Base Urls").fill(
            "https://a.example.org,https://b.example.org,https://c.example.org"
        )
        _save(page, store, 2)
        assert store.posts[1] == {
            "allowed_base_urls": "https://a.example.org,https://b.example.org,https://c.example.org"
        }
        browser.close()


@pytest.mark.parametrize("mode", ["foreground", "task"])
def test_a_non_docker_apply_also_refreshes_fields_another_session_changed(mode: str) -> None:
    # Foreground and task-scheduled installs answer without a host command and
    # without a restart, so they fall through the apply branches. They persisted
    # the write just the same and must refresh the other session's changes.
    store = _Store(allowed="https://b.example.org")
    store.apply_mode = mode
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        _open_settings(page, store)
        expect(_input_for(page, "Allowed Base Urls")).to_have_value("https://b.example.org")

        store.allowed = "https://a.example.org,https://b.example.org"

        _input_for(page, "Timeout Seconds").fill("8")
        _apply(page, store, 1)
        expect(_input_for(page, "Allowed Base Urls")).to_have_value(
            "https://a.example.org,https://b.example.org"
        )

        _input_for(page, "Allowed Base Urls").fill(
            "https://a.example.org,https://b.example.org,https://c.example.org"
        )
        _save(page, store, 1)
        assert store.posts[0] == {
            "allowed_base_urls": "https://a.example.org,https://b.example.org,https://c.example.org"
        }
        browser.close()
