"""The `turns` section of the beacon's session event, below the proxy.

What the section says about a sequence of turns the proxy has already
described. The path from a request on the wire is in test_turn_telemetry.py.
"""

from __future__ import annotations

import pytest

from headroom.telemetry import turns as T
from headroom.telemetry.turns import TurnObservation
from tests.test_beacon_schema_v2 import emit, turn_outcome


@pytest.fixture(autouse=True)
def _fresh_conversations():
    T.reset_conversations()
    yield
    T.reset_conversations()


def test_a_resent_request_counts_its_retrieval_once_and_an_unseen_marker_has_no_lag():
    """A client that retries re-sends the same assistant turn. And a marker
    from before a restart can be retrieved, but not dated."""
    asked = TurnObservation(
        assistant_index=3,
        tool_calls=1,
        tool_categories=tuple(int(name == "retrieve") for name in T.TOOL_CATEGORIES),
        retrievals=[("ab" * 12, "ccr_backed")],
    )
    turns = emit(turn_outcome(asked), turn_outcome(asked), turn_outcome(None))["turns"]
    assert (turns["n"], turns["dropped"]) == (2, 1)
    assert turns["retrieval"]["by"] == [
        {"class": "ccr_backed", "n": 1, "rode_along": 0, "lag_unknown": 1, "lag": [0] * 8}
    ]


@pytest.mark.parametrize(
    ("client", "expected"),
    [
        ("codex", "codex"),
        ("Claude-Code", "claude_code"),
        (None, "unidentified"),
        ("acme_bot", "other"),
    ],
)
def test_a_row_names_the_harness_from_the_closed_list(client, expected):
    """A session can hold several harnesses, so each row says which sent it:
    by position in a fixed list, never by whatever the caller called itself."""
    rows = emit(turn_outcome(TurnObservation(), client=client))["turns"]["rows"]
    harness = int(rows["data"][0].split(".")[rows["fields"].split(".").index("harness")])

    assert T.HARNESSES[harness] == expected


def test_sampled_rows_are_not_sent_in_the_order_the_turns_happened():
    """A row has no position in the session: ten turns that arrive with nine
    tool calls down to none do not leave in that order."""
    arriving = list(range(9, -1, -1))
    rows = emit(*(turn_outcome(TurnObservation(tool_calls=calls)) for calls in arriving))["turns"][
        "rows"
    ]
    position = rows["fields"].split(".").index("tool_calls")
    sent = [int(row.split(".")[position]) for row in rows["data"]]

    assert sorted(sent) == sorted(arriving), "a turn is missing from the sample"
    assert rows["data"] == sorted(rows["data"])
    assert sent != arriving


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        ("ccr_backed:table", "ccr_backed"),
        ("lossless:table", "ccr_backed"),
        ("lossless_json", "ccr_backed"),
        ("log", "lossy_retrievable"),
        ("read_lifecycle:stale", "lossy_retrievable"),
        ("", "unknown"),
        (None, "unknown"),
    ],
)
def test_a_marked_fold_is_classed_by_the_prefix_of_its_stored_strategy(stored, expected):
    """By prefix, so a strategy this version has never heard of is classed
    right as long as its name starts with its class."""
    assert T.retrievable_class(stored) == expected


@pytest.mark.parametrize(
    ("transforms", "expected"),
    [
        (["router:tool_result:lossless_table"], "lossless"),
        (
            ["router:tool_result:terminal_cleanup", "anthropic:tool_schema_compaction"],
            "terminal_cleanup",
        ),
        # A lossless step followed by a compressor is a cut.
        (["router:tool_result:lossless_json+kompress"], "lossy"),
        # Two classes, or a fold that names none: no way to tell which changed it.
        (["router:tool_result:lossless_table", "router:tool_result:terminal_cleanup"], "rewritten"),
        (["router:tool_result:lossless_table", "router:tool_result:smart_crusher"], "rewritten"),
        (["router:tool_result:lossless_table", "router:read_kompress_exp"], "rewritten"),
        (["router:excluded:tool", "router:protected:user_message"], "rewritten"),
        ([], "rewritten"),
    ],
)
def test_a_changed_result_is_classed_only_when_the_labels_leave_no_doubt(transforms, expected):
    assert T.rewritten_class(transforms) == expected


def _row(payload, name):
    rows = payload["turns"]["rows"]
    return int(rows["data"][0].split(".")[rows["fields"].split(".").index(name)])


def test_the_closed_lists_keep_their_order():
    """Stored rows hold positions in these lists. A name inserted anywhere
    but the end changes what every row already stored means."""
    assert T.HARNESSES[:18] == (
        "other", "unidentified", "aider", "anthropic_cli", "antigravity", "claude",
        "claude_code", "claude_vscode", "codex", "copilot", "cursor", "droid",
        "grok_build", "omp", "openclaw", "opencode", "strands", "zed",
    )  # fmt: skip
    assert T.TOOL_CATEGORIES[:13] == (
        "other", "mcp", "retrieve", "read", "bash", "grep", "glob", "edit", "write",
        "web_fetch", "web_search", "task", "todo",
    )  # fmt: skip
    assert T.FOLD_CLASSES[:8] == (
        "unknown", "passthrough", "lossless", "terminal_cleanup", "lossy_retrievable",
        "ccr_backed", "lossy", "rewritten",
    )  # fmt: skip
    assert T.MODEL_FAMILIES[:8] == (
        "other", "opus", "sonnet", "haiku", "fable", "mythos", "gpt", "gemini",
    )  # fmt: skip


def test_a_turn_of_mixed_tools_has_a_value_no_category_can_grow_into():
    mixed = TurnObservation(tool_calls=2, tool_categories=(0, 0, 0, 1, 1, *[0] * 8))

    assert _row(emit(turn_outcome(mixed)), "tool") == 99


def test_a_request_skipped_by_design_is_not_a_dropped_one():
    """A response-cache hit never had a body to compare. Counting it with
    the turns telemetry failed to read would hide how often that happens."""
    turns = emit(
        turn_outcome(TurnObservation()), turn_outcome(None), turn_outcome(None, skipped=True)
    )["turns"]

    assert (turns["n"], turns["dropped"], turns["skipped"]) == (1, 1, 1)
    assert emit(turn_outcome(None, skipped=True))["turns"]["skipped"] == 1


def test_a_marker_emitted_again_with_its_own_retrieval_keeps_the_real_lag():
    """Identical content gets the same hash, so the turn that retrieves an
    old marker can also carry a new result folded behind it."""
    marker = "cd" * 12
    fold = [(900, 40, "lossy_retrievable", [marker])]
    retrieve = tuple(int(name == "retrieve") for name in T.TOOL_CATEGORIES)
    turns = emit(
        turn_outcome(TurnObservation(new_results=1, folds=fold)),
        turn_outcome(TurnObservation()),
        turn_outcome(TurnObservation()),
        turn_outcome(
            TurnObservation(
                assistant_index=5,
                tool_calls=1,
                tool_categories=retrieve,
                retrievals=[(marker, "unknown")],
                new_results=1,
                folds=fold,
            )
        ),
    )["turns"]

    (by,) = turns["retrieval"]["by"]
    assert by["lag"] == [0, 0, 1, 0, 0, 0, 0, 0]  # asked on turn 3, written on turn 1
    assert turns["markers_emitted"] == 1


def test_retrievals_past_the_read_limit_are_not_counted_as_calls_riding_along():
    """Only the first 64 retrievals of a turn are read. The rest are still
    retrievals, not other tools sharing the turn."""
    only_retrievals = TurnObservation(
        assistant_index=1,
        tool_calls=70,
        tool_categories=tuple(70 * int(name == "retrieve") for name in T.TOOL_CATEGORIES),
        retrievals=[(f"{n:024x}", "unknown") for n in range(64)],
    )
    payload = emit(turn_outcome(only_retrievals))

    assert payload["turns"]["retrieval"]["by"][0]["rode_along"] == 0
    assert _row(payload, "others") == 0


def test_the_idle_gap_does_not_include_the_request_that_ended_it():
    """Outcomes are stamped when the response completes. A reply that took
    40 seconds after 25 idle ones waited 25 seconds, not 65."""
    payload = emit(
        turn_outcome(TurnObservation()),
        turn_outcome(TurnObservation(), total_latency_ms=40_000.0, cache_read_tokens=10),
        step=65.0,
    )

    assert payload["turns"]["gap"]["hits"] == [1, 0, 0, 0, 0, 0, 0]


def test_the_conversation_the_proxy_names_wins_over_the_outcomes_key():
    """An outcome carries a conversation key only when savings are booked
    against one. The proxy can know the conversation on turns that book none,
    and without it every such turn would look like a conversation's first."""
    payload = emit(
        turn_outcome(TurnObservation(), conversation="thread", conversation_key=None),
        turn_outcome(
            TurnObservation(), conversation="thread", conversation_key=None, cache_read_tokens=5
        ),
    )

    assert sum(payload["turns"]["gap"]["hits"]) == 1


def test_a_response_cache_hit_does_not_restart_the_prompt_caches_idle_clock():
    """The proxy answered it without calling the provider, so the provider's
    cache has been idle since the turn before."""
    payload = emit(
        turn_outcome(TurnObservation()),
        turn_outcome(None, skipped=True, from_response_cache=True),
        turn_outcome(TurnObservation(), cache_read_tokens=10),
        step=20.0,
    )

    assert payload["turns"]["gap"]["hits"] == [0, 1, 0, 0, 0, 0, 0]  # 40 s, not 20


def test_the_worker_accepts_exactly_the_names_the_client_can_send():
    """The Worker drops a name it does not list, silently. Each of its lists
    is held equal to the client's, and its row layout to the client's fields."""
    import re
    from pathlib import Path

    worker = (Path(__file__).resolve().parents[1] / "deploy/beacon/worker.js").read_text()

    def names(constant: str) -> set[str]:
        match = re.search(rf"const {constant} =\s*/\^\(\?:([a-z_|]+)\)\$/;", worker)
        assert match, f"{constant} not found in worker.js"
        return set(match.group(1).split("|"))

    assert names("TURN_TOOL") == set(T.TOOL_CATEGORIES)
    assert names("TURN_FOLD") == set(T.FOLD_CLASSES)
    assert names("TURN_MISS") == set(T.CACHE_MISS_REASONS)
    assert names("TURN_STOP") == set(T.STOP_REASONS)
    layouts = re.search(r"const TURN_ROW_LAYOUTS = \[(.*?)\n\];", worker, re.S)
    assert layouts, "TURN_ROW_LAYOUTS not found in worker.js"
    assert "".join(re.findall(r"'([a-z_.]+)'", layouts.group(1))) == ".".join(T.ROW_FIELDS)
