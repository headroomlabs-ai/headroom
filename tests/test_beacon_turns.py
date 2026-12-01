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
