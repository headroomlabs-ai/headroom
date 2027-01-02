from __future__ import annotations

import pytest

from headroom.ccr.tool_injection import CCRToolInjector
from headroom.proxy.ccr_marker_policy import has_new_ccr_markers


def _hashes(*contents: str) -> list[str]:
    injector = CCRToolInjector(
        provider="anthropic",
        inject_tool=False,
        inject_system_instructions=False,
    )
    injector.scan_for_markers([{"role": "user", "content": content} for content in contents])
    return injector.detected_hashes


def test_has_new_ccr_markers_filters_replayed_forwarded_markers() -> None:
    marker = "[100 items compressed to 10. Retrieve more: hash=abc123def456abc123def456]"

    assert (
        has_new_ccr_markers(
            current_detected_hashes=_hashes(marker),
            previous_forwarded_messages=[{"role": "user", "content": marker}],
            provider="anthropic",
        )
        is False
    )


def test_source_line_span_marker_is_still_detected() -> None:
    # The compressor annotates the count with a source-line span (#2586); the
    # retrieval hash must still be extracted from the enriched marker.
    marker = "[122 items compressed to 27 (from 5 source lines). Retrieve more: hash=c00eb437e5e5c00eb437e5e5]"
    assert _hashes(marker) == ["c00eb437e5e5c00eb437e5e5"]


def test_new_marker_with_integrity_clause_is_detected() -> None:
    # Issue #3098: marker includes "Original content preserved."
    marker = (
        "[122 items compressed to 27 (from 5 source lines). "
        "Original content preserved. Retrieve more: hash=c00eb437e5e5c00eb437e5e5]"
    )
    assert _hashes(marker) == ["c00eb437e5e5c00eb437e5e5"]


def test_has_new_ccr_markers_detects_hash_not_seen_in_previous_forward() -> None:
    old = "[100 items compressed to 10. Retrieve more: hash=abc123def456abc123def456]"
    new = "[50 items compressed to 5. Retrieve more: hash=deadbeefdeadbeefdeadbeef]"

    assert (
        has_new_ccr_markers(
            current_detected_hashes=_hashes(old, new),
            previous_forwarded_messages=[{"role": "user", "content": old}],
            provider="anthropic",
        )
        is True
    )


def test_has_new_ccr_markers_treats_missing_previous_forward_as_new() -> None:
    marker = "[100 items compressed to 10. Retrieve more: hash=abc123def456abc123def456]"

    assert (
        has_new_ccr_markers(
            current_detected_hashes=_hashes(marker),
            previous_forwarded_messages=None,
            provider="anthropic",
        )
        is True
    )


def test_has_new_ccr_markers_returns_false_without_current_hashes() -> None:
    assert (
        has_new_ccr_markers(
            current_detected_hashes=[],
            previous_forwarded_messages=None,
            provider="anthropic",
        )
        is False
    )


@pytest.mark.parametrize("path", ["single", "batch", "remote"])
def test_kompress_keeps_text_verbatim_when_the_store_refuses_it(monkeypatch, path) -> None:
    from headroom.transforms.kompress_compressor import KompressCompressor
    from headroom.transforms.kompress_remote import RemoteKompressCompressor

    text = "line one\nline two\nline three " * 20
    if path == "remote":

        class _Response:
            status_code = 200

            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return {"compressed": "short text", "compression_ratio": 0.2}

        class _Client:
            def post(self, url, headers=None, json=None):  # noqa: A002, ANN001
                return _Response()

        monkeypatch.setattr(
            "headroom.transforms.kompress_remote.store_kompress_in_ccr", lambda *a, **k: None
        )
        remote = RemoteKompressCompressor("https://ml.example.invalid")
        remote._client = _Client()
        remote.config.enable_ccr = True
        assert remote.compress(text).compressed == text
        return

    compressor = KompressCompressor()
    compressor.config.enable_ccr = True
    monkeypatch.setattr(compressor, "_should_use_sequential_fallback", lambda: False)
    monkeypatch.setattr(compressor, "_store_in_ccr", lambda *a, **k: None)
    monkeypatch.setattr(
        "headroom.transforms.kompress_compressor._load_kompress",
        lambda *a, **k: (_FakeModel(), _FakeTokenizer(), "onnx"),
    )
    result = compressor.compress(text) if path == "single" else compressor.compress_batch([text])[0]
    assert result.compressed == text
