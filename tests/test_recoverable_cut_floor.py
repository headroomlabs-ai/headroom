"""A cut the agent may have to fetch back must save more than the fetch costs."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from headroom.transforms.content_router import (
    MIN_RECOVERABLE_CUT_CHARS,
    ContentRouter,
    ContentRouterConfig,
)


def _router() -> ContentRouter:
    return ContentRouter(ContentRouterConfig(enable_kompress=False))


def _diff(hunks: int) -> str:
    """Two changed lines per hunk inside more context than the compressor keeps."""
    lines = ["diff --git a/app.py b/app.py", "--- a/app.py", "+++ b/app.py"]
    for h in range(hunks):
        start = h * 50 + 1
        lines.append(f"@@ -{start},22 +{start},22 @@")
        lines += [f" before_{h}_{i} = load_setting('before', {h}, {i})" for i in range(10)]
        lines += [f"-old_{h} = {h}", f"+new_{h} = {h + 1}"]
        lines += [f" after_{h}_{i} = load_setting('after', {h}, {i})" for i in range(10)]
    return "\n".join(lines) + "\n"


def _config(services: int) -> str:
    return "services:\n" + "".join(
        f"  # Why service {i} exists, and what goes wrong when it is changed.\n"
        f"  svc_{i}:\n    port: {8000 + i}\n    image: app-{i}:latest\n"
        for i in range(services)
    )


@pytest.mark.parametrize("build", [_diff, _config])
def test_small_recoverable_cuts_are_not_made(build) -> None:  # noqa: ANN001
    small, large = build(4), build(200)
    assert "hash=" not in _router().compress(small).compressed
    cut = _router().compress(large).compressed
    assert "hash=" in cut, "a large cut is still made"
    assert len(large) - len(cut) >= MIN_RECOVERABLE_CUT_CHARS


@pytest.mark.parametrize("words", [400, 4000])
def test_kompress_follows_the_same_floor(monkeypatch: pytest.MonkeyPatch, words: int) -> None:
    text = " ".join(f"word{i}" for i in range(words))
    half = text[: len(text) // 2] + " [Retrieve more: hash=0123456789abcdef01234567]"
    kompress = SimpleNamespace(
        is_ready=lambda: True,
        compress=lambda _text, **_kwargs: SimpleNamespace(
            compressed=half,
            compressed_tokens=words // 2,
            original_tokens=words,
            cache_key="0123456789abcdef01234567",
        ),
    )
    router = ContentRouter(ContentRouterConfig())
    monkeypatch.setattr(router, "_get_kompress", lambda: kompress)

    out, _ = router._try_ml_compressor(text, "", None)

    large = len(text) - len(half) >= MIN_RECOVERABLE_CUT_CHARS
    assert out == (half if large else text)
    assert large == (words == 4000)


def test_a_page_read_by_opencode_keeps_its_markup() -> None:
    """Its wrapper hid the tool's name, so the page's text was extracted and the
    markup the agent was about to edit was gone, with nothing to fetch back."""
    rows = ["<!doctype html>", "<html><head><title>Orders</title></head><body>"]
    rows += [f"<div class='row'><span id='s{i}'>Order {i}</span></div>" for i in range(200)]
    body = "\n".join(f"{n}: {row}" for n, row in enumerate([*rows, "</body></html>"], 1))
    read = f"<path>/w/a.html</path>\n<type>file</type>\n<content>\n{body}\n</content>"

    assert "<span id='s150'>" in _router().compress(read).compressed
