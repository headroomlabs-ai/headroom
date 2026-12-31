"""The Rust lossless pass as exposed on ``headroom._core``."""

from __future__ import annotations

import pytest

core = pytest.importorskip("headroom._core")


def test_compact_lossless_keeps_colour_codes() -> None:
    text = "\x1b[32mok\x1b[0m test_a\n\x1b[31mFAILED\x1b[0m test_b\n"
    assert core.compact_lossless(text, "build") == (text, None)


def test_terminal_cleanup_is_a_separate_step() -> None:
    text = "\x1b[32mok\x1b[0m test_a\n\x1b[31mFAILED\x1b[0m test_b\n"
    assert core.terminal_cleanup(text) == "ok test_a\nFAILED test_b\n"
    assert core.terminal_cleanup("plain\n") is None


def test_compact_lossless_returns_input_when_nothing_applies() -> None:
    assert core.compact_lossless("plain words\n", "text") == ("plain words\n", None)


def test_compact_lossless_tables_a_json_array_only_when_it_decodes_back() -> None:
    rows = ",".join(f'{{"id":{i},"name":"user_{i}","ok":true}}' for i in range(8))
    out, strategy = core.compact_lossless(f"[{rows}]", "json_array")
    assert strategy == "csv_schema"
    assert out.startswith("[8]{")


def test_compact_lossless_rejects_an_unknown_content_type() -> None:
    with pytest.raises(ValueError, match="unknown content type"):
        core.compact_lossless("x", "spreadsheet")


def test_step_functions_invert_each_other() -> None:
    text = "src/x/a.rs:3:x\nsrc/x/b.rs:9:y\n"
    assert core.lossless_search_dir_unheading(core.lossless_search_dir_heading(text)) == text
    assert core.lossless_expand_runs("x\n... (repeated 9 times)\n", 4) is None
