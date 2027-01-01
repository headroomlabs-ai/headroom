"""Returning only the matching lines of an original (HEADROOM_CCR_SLICE)."""

from __future__ import annotations

import asyncio
import json
import re
import time
import tracemalloc

import pytest

from headroom.ccr.slicing import MAX_CHARS, slice_original
from headroom.ccr.tool_calls import parse_ccr_tool_calls
from headroom.ccr.tool_injection import create_ccr_tool_definition

PROVIDERS = ["anthropic", "openai", "openai_responses", "google"]
ORIGINAL = "".join(f"row {n}\n" for n in range(1, 101))


def test_a_call_with_only_the_hash_returns_the_whole_original() -> None:
    big = "x\n" * MAX_CHARS
    assert slice_original(big, {"hash": "a" * 24}) == (big, {})


def test_matching_lines_keep_their_numbers_and_say_what_was_left_out() -> None:
    content, notes = slice_original(ORIGINAL, {"query": "ROW 5", "context_lines": 1})

    assert content.startswith("4: row 4\n5: row 5\n6: row 6\n...\n49: row 49\n")
    assert (notes["total_lines"], notes["matching_lines"], notes["matches"]) == (100, 11, 11)
    assert notes["lines_not_shown"] == 100 - notes["lines_shown"]
    assert "whole original" in notes["note"]


def test_an_empty_result_does_not_read_as_proof_of_absence() -> None:
    content, notes = slice_original(ORIGINAL, {"query": "missing"})

    assert content == ""
    assert "Searched all 100 lines; 0 contain the text." in notes["note"]
    assert "does not show the information is absent" in notes["note"]


def test_a_line_range_is_inclusive_and_counts_stay_whole() -> None:
    content, notes = slice_original(ORIGINAL, {"start_line": 2, "end_line": 3})
    assert content == "2: row 2\n3: row 3\n"
    assert notes["lines_not_shown"] == 98

    _, notes = slice_original(ORIGINAL, {"query": "row 7", "start_line": 1, "end_line": 5})
    assert (notes["matching_lines"], notes["matching_lines_shown"]) == (11, 0)
    assert "None of them is in the line range" in notes["note"]


def test_one_long_json_line_is_searched_in_excerpts() -> None:
    line = json.dumps([{"id": n, "name": f"item-{n}"} for n in range(5000)])

    content, notes = slice_original(line, {"query": 'item-4321"'})

    assert '"item-4321"' in content and len(content) < 1000
    assert content.startswith("1 (chars ")
    assert (notes["total_lines"], notes["matching_lines"]) == (1, 1)


def test_a_reply_is_bounded_and_says_where_to_continue() -> None:
    big = "needle " + "y" * 500 + "\n"
    content, notes = slice_original(big * 1000, {"query": "needle"})

    assert len(content) <= MAX_CHARS
    assert notes["matching_lines"] == 1000
    assert f"Continue with start_line={notes['lines_shown'] + 1}." in notes["note"]


def test_query_is_plain_text_and_cannot_stall() -> None:
    started = time.monotonic()
    _, notes = slice_original("a" * 200_000 + "!", {"query": "(a+)+$"})
    assert notes["matches"] == 0 and time.monotonic() - started < 2


@pytest.mark.parametrize("provider", PROVIDERS)
def test_the_tool_definition_changes_only_when_switched_on(monkeypatch, provider) -> None:
    monkeypatch.delenv("HEADROOM_CCR_SLICE", raising=False)
    off = json.dumps(create_ccr_tool_definition(provider))

    monkeypatch.setenv("HEADROOM_CCR_SLICE", "1")
    on = json.dumps(create_ccr_tool_definition(provider))
    assert '"query"' in on and '"query"' not in off

    monkeypatch.delenv("HEADROOM_CCR_SLICE")
    assert json.dumps(create_ccr_tool_definition(provider)) == off


def test_the_proxy_answers_a_call_with_only_the_part_asked_for(monkeypatch) -> None:
    from headroom.ccr.response_handler import CCRResponseHandler

    monkeypatch.setenv("HEADROOM_CCR_SLICE", "1")
    key = "c" * 24
    call = {"id": "t1", "name": "headroom_retrieve", "input": {"hash": key, "query": "row 42"}}
    calls, _ = parse_ccr_tool_calls({"content": [{"type": "tool_use", **call}]}, "anthropic")
    assert calls[0].arguments["query"] == "row 42"

    class History:
        searchable = True

        def get(self, _key: str) -> str:
            return ORIGINAL

    body = json.loads(CCRResponseHandler()._execute_retrieval(calls[0], History()).content)
    assert "42: row 42" in body["original_content"]
    assert "row 90" not in body["original_content"]
    assert body["matching_lines"] == 1


def test_the_mcp_tool_returns_the_same_part(monkeypatch) -> None:
    pytest.importorskip("mcp", reason="MCP SDK required")
    from headroom.ccr.mcp_server import HeadroomMCPServer

    async def retrieve(_hash: str) -> dict:
        return {"original_content": ORIGINAL}

    server = object.__new__(HeadroomMCPServer)
    monkeypatch.setattr(server, "_retrieve_content", retrieve, raising=False)
    monkeypatch.setenv("HEADROOM_CCR_SLICE", "1")

    reply = asyncio.run(server._handle_retrieve({"hash": "c" * 24, "query": "row 42"}))

    body = json.loads(reply[0].text)
    assert "42: row 42" in body["original_content"] and body["matching_lines"] == 1


def test_a_line_shown_in_part_is_said_so_and_never_loops() -> None:
    _, notes = slice_original("z" * 300_000, {"start_line": 1})
    assert notes["lines_shortened"] == 1 and "Continue" not in notes["note"]

    _, notes = slice_original("needle\n" + "q" * 5000, {"query": "needle"})
    assert notes["lines_shortened"] == 1 and "only in part" in notes["note"]


@pytest.mark.parametrize("bad", ["\u00b2", "9" * 5000, True, 1.5])
def test_a_bad_line_number_is_ignored(bad: object) -> None:
    assert slice_original(ORIGINAL, {"start_line": bad}) == (ORIGINAL, {})


def _services(count: int, runbook_words: int) -> str:
    return json.dumps(
        {
            "services": [
                {"name": f"svc-{n}", "docs": {"runbook": "step " * runbook_words + f"token-{n}."}}
                for n in range(count)
            ]
        },
        separators=(",", ":"),
    )


def test_a_match_in_one_line_json_returns_its_whole_record() -> None:
    """The value asked for sits past any fixed number of characters from the name."""
    content, _ = slice_original(_services(400, 200), {"query": '"svc-231"'})
    assert "token-231." in content and "token-229." not in content
    assert len(content) < 3000


def test_a_match_on_a_key_returns_the_object_under_it() -> None:
    line = json.dumps({f"svc-{n}": {"note": "x" * 900, "port": 9000 + n} for n in range(50)})
    content, _ = slice_original(line, {"query": "svc-31", "context_lines": 0})
    assert '"port": 9031' in content


def test_brackets_and_quotes_inside_strings_do_not_end_a_record() -> None:
    rows = [{"id": f"r{n}", "text": 'a "}]" b ' * 60, "end": f"last-{n}"} for n in range(90)]
    content, _ = slice_original(json.dumps(rows), {"query": '"r40"', "context_lines": 0})
    assert "last-40" in content


def test_a_record_too_large_to_show_can_be_widened() -> None:
    line = _services(3, 1500)
    content, notes = slice_original(line, {"query": '"svc-1"'})
    assert len(content) < 1000 and "raise context_lines" in notes["note"]
    wider, _ = slice_original(line, {"query": '"svc-1"', "context_lines": 50})
    assert len(wider) > 9000


def test_many_matches_keep_short_excerpts_so_more_of_them_fit() -> None:
    line = _services(400, 700)
    content, _ = slice_original(line, {"query": '"name"'})
    assert content.count('"name"') > 150


def test_finding_records_does_not_stall_on_text_that_is_not_json() -> None:
    started = time.monotonic()
    slice_original('needle "' + '\\\\"' * 300_000 + "{" * 300_000, {"query": "needle"})
    slice_original("needle " + '\\\\"' * 300_000, {"query": "needle"})
    assert time.monotonic() - started < 2


def test_a_match_too_large_to_show_whole_is_not_crowded_out_by_its_context() -> None:
    rows = ",".join(f'{{"status":"ok","n":{n}}}' for n in range(9000))
    content, notes = slice_original(f"header\n[{rows}]", {"query": '"status"'})
    assert content.count('"status"') > 1000 and len(content) <= MAX_CHARS
    first, last, text = re.match(r"2 \(chars (\d+)-(\d+) of \d+\): (.*)\n", content).groups()
    assert int(last) - int(first) + 1 == len(text)
    assert notes["matching_lines_shown"] == 1 and "Stopped at" in notes["note"]


def test_context_stays_inside_the_line_range_asked_for() -> None:
    content, _ = slice_original(ORIGINAL, {"query": "row 50", "start_line": 50, "end_line": 50})
    assert content == "50: row 50\n"
    content, _ = slice_original(ORIGINAL, {"query": "row 50", "start_line": 49, "end_line": 51})
    assert content == "49: row 49\n50: row 50\n51: row 51\n"


def test_a_long_query_is_matched_whole() -> None:
    shared = "p" * 600
    _, notes = slice_original(f"{shared} status=ok", {"query": f"{shared} status=error"})
    assert notes["matches"] == 0


def test_long_context_gives_way_to_the_first_match() -> None:
    for before in (19, 20, 40):
        lines = ["c" * 6000] * before + ["d" * 6000 + " needle " + "e" * 6000, "last"]
        content, notes = slice_original("\n".join(lines), {"query": "needle", "context_lines": 50})
        assert " needle " in content and notes["matching_lines_shown"] == 1
        assert content.endswith("last\n")


def test_millions_of_matches_on_one_line_cost_no_memory_each() -> None:
    line = "a" * 2_000_000
    tracemalloc.start()
    try:
        _, notes = slice_original(line, {"query": "a"})
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert notes["matches"] == 2_000_000 and peak < 5 * len(line)


def test_a_line_whose_matches_do_not_all_fit_is_left_for_the_next_reply() -> None:
    many = ("needle" + "g" * 10_994) * 10
    lines = ["c" * 6000] * 20 + ["needle"] + ["c" * 6000] * 3 + [many, "last"]
    arguments = {"query": "needle", "context_lines": 50}
    content, notes = slice_original("\n".join(lines), arguments)
    assert content.startswith("21: needle") and "Continue with start_line=25." in notes["note"]
    content, _ = slice_original("\n".join(lines), {**arguments, "start_line": 25})
    assert content.count("needle") == 10

    content, _ = slice_original("\n".join(["c" * 6000] * 8 + [many]), arguments)
    assert content.count("needle") == 10
