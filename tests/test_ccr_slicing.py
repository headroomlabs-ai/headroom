"""Returning only the matching lines of an original (HEADROOM_CCR_SLICE)."""

from __future__ import annotations

import asyncio
import json
import time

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
    monkeypatch.delenv("HEADROOM_CCR_FOLLOWUP_NOTE", raising=False)
    off = json.dumps(create_ccr_tool_definition(provider))

    monkeypatch.setenv("HEADROOM_CCR_SLICE", "1")
    on = json.dumps(create_ccr_tool_definition(provider))
    assert '"query"' in on and '"query"' not in off

    monkeypatch.delenv("HEADROOM_CCR_SLICE")
    assert json.dumps(create_ccr_tool_definition(provider)) == off

    monkeypatch.setenv("HEADROOM_CCR_FOLLOWUP_NOTE", "1")
    assert "still stands" in json.dumps(create_ccr_tool_definition(provider))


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
