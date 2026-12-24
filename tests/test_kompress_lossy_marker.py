"""Kompress output must not read as exact text (#5387).

Kompress drops words inside each line, so the text above its marker is a
shortened rendering, not the tool's real output. The marker and the
retrieval tool description have to say so; otherwise a model quotes the
compressed lines as file content, treats the retrieved original as a
contradiction, and re-runs the command to check.
"""

from __future__ import annotations

from headroom.ccr.tool_injection import CCR_TOOL_DESCRIPTION, CCRToolInjector
from headroom.transforms.kompress_compressor import ccr_retrieval_marker

_HASH = "abc123def456abc123def456"

# The marker emitted before #5387. Markers already sitting in client
# histories keep this wording, so the scanner must still read it.
_LEGACY_MARKER = (
    "[33 words compressed to 25 (from 2 source lines). "
    f"Original content preserved. Retrieve more: hash={_HASH}]"
)


def _marker() -> str:
    return ccr_retrieval_marker(33, 25, "line one\nline two", _HASH)


def test_marker_says_the_text_above_is_not_exact() -> None:
    marker = _marker()
    assert "Lossy" in marker
    assert "not exact" in marker
    # The old clause read as "what you see is the original".
    assert "Original content preserved" not in marker


def test_marker_still_says_the_original_is_intact() -> None:
    # #3098: without this, agents read a marker as data corruption.
    assert "Original intact" in _marker()


def test_marker_keeps_counts_source_span_and_retrieval_phrase() -> None:
    marker = _marker()
    assert "33 words compressed to 25" in marker
    assert "(from 2 source lines)" in marker  # #2586
    # Six parsers key on this exact phrase; it must not change.
    assert f"Retrieve more: hash={_HASH}]" in marker


def test_standard_pattern_reads_new_and_legacy_markers() -> None:
    standard = CCRToolInjector(provider="anthropic")._marker_patterns[0]
    for marker in (_marker(), _LEGACY_MARKER):
        match = standard.search(marker)
        assert match is not None, marker
        assert match.group(3) == _HASH


def test_scanner_detects_hash_in_new_and_legacy_markers() -> None:
    for marker in (_marker(), _LEGACY_MARKER):
        injector = CCRToolInjector(
            provider="anthropic", inject_tool=False, inject_system_instructions=False
        )
        injector.scan_for_markers([{"role": "user", "content": "kept text" + marker}])
        assert injector.detected_hashes == [_HASH]


def test_tool_description_says_compressed_text_is_not_exact() -> None:
    assert "not exact" in CCR_TOOL_DESCRIPTION
    assert "authoritative" in CCR_TOOL_DESCRIPTION
