"""The `turns` section of the beacon's session event, below the proxy.

What the section says about a sequence of turns the proxy has already
described. The path from a request on the wire is in test_turn_telemetry.py.
"""

from __future__ import annotations

import itertools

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
    assert T.TTL_CLASSES[:5] == ("none", "5m", "1h", "other", "implicit")
    assert T.COLD_EVENTS[:7] == (
        "none", "first_turn", "model_switch", "tools_changed", "system_changed",
        "history_rewritten", "endpoint_changed",
    )  # fmt: skip
    assert T.ENDPOINTS[:6] == ("other", "anthropic", "bedrock", "vertex", "openai", "azure")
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

    assert payload["turns"]["gap"]["hits"] == [1, *[0] * 9]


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

    assert payload["turns"]["gap"]["hits"] == [0, 1, *[0] * 8]  # 40 s, not 20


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
    assert set(
        re.search(r"const TURN_TTL = /\^\(\?:([a-z0-9_|]+)\)\$/;", worker).group(1).split("|")
    ) == set(T.TTL_CLASSES)
    assert names("TURN_COLD") == set(T.COLD_EVENTS)
    assert names("TURN_ENDPOINT") == set(T.ENDPOINTS)
    layouts = re.search(r"const TURN_ROW_LAYOUTS = \[(.*?)\n\];", worker, re.S)
    assert layouts, "TURN_ROW_LAYOUTS not found in worker.js"
    assert "".join(re.findall(r"'([a-z_.]+)'", layouts.group(1))) == ".".join(T.ROW_FIELDS)


# ---------------------------------------------------------------------------
# what a prompt-cache estimator needs
# ---------------------------------------------------------------------------


def _rows(payload, name):
    rows = payload["turns"]["rows"]
    position = rows["fields"].split(".").index(name)
    return sorted(int(row.split(".")[position]) for row in rows["data"])


def test_turns_are_counted_by_the_cache_lifetime_and_breakpoints_they_asked_for():
    payload = emit(
        turn_outcome(TurnObservation(ttl="5m", breakpoints=2)),
        turn_outcome(TurnObservation(ttl="1h", breakpoints=4)),
        turn_outcome(TurnObservation(ttl="implicit")),
        turn_outcome(TurnObservation(ttl="forever")),
    )
    turns = payload["turns"]

    assert turns["ttl"] == [
        {"ttl": "none", "n": 1},
        {"ttl": "5m", "n": 1},
        {"ttl": "1h", "n": 1},
        {"ttl": "implicit", "n": 1},
    ]
    assert turns["hist"]["breakpoints"] == {"edges": [1, 2, 3, 4], "counts": [2, 0, 1, 0, 1]}
    assert _rows(payload, "ttl") == [0, 1, 2, 4]


def test_the_idle_gap_is_reported_against_the_cache_lifetime_with_early_evictions():
    """300 idle seconds are a whole five-minute lifetime and a twelfth of a
    one-hour one. A miss with nothing changed, inside the lifetime the request
    itself asked for, is an early eviction, whatever the proxy's tracker, which
    times every request against one lifetime, made of it."""

    def third_turn(ttl, cache_read_tokens=0, **observed):
        quiet = {"total_latency_ms": 0.0, "cache_read_tokens": cache_read_tokens}
        T.reset_conversations()
        return emit(
            turn_outcome(TurnObservation(ttl=ttl, history=(1, 2))),
            turn_outcome(TurnObservation(ttl="5m"), conversation="other"),
            turn_outcome(TurnObservation(ttl=ttl, **{"history": (1, 2, 3), **observed}), **quiet),
            step=150.0,
        )

    hour = third_turn("1h", cache_read_tokens=9)
    five = third_turn("5m")
    early = third_turn("1h", cache_miss="ttl_expiry", cache_ttl_s=300)
    rewritten = third_turn("1h", cache_miss="ttl_expiry", history=(1, 9, 8), assistant_index=1)
    implicit = third_turn("implicit", cache_ttl_s=600)
    unknown = third_turn("none", cache_ttl_s=300)

    assert hour["turns"]["gap_ratio"]["edges"] == [0.5, 0.9, 1.0, 1.1, 2.0]
    assert hour["turns"]["gap_ratio"]["hits"] == [1, 0, 0, 0, 0, 0]
    assert five["turns"]["gap_ratio"]["misses"] == [0, 0, 0, 1, 0, 0]
    assert early["turns"]["gap_ratio"]["early"] == [1, 0, 0, 0, 0, 0]
    assert five["turns"]["gap_ratio"]["early"] == [0] * 6, "a lifetime that is over"
    assert rewritten["turns"]["gap_ratio"]["early"] == [0] * 6, "a changed prefix"
    assert rewritten["turns"]["gap_ratio"]["misses"] == [1, 0, 0, 0, 0, 0]
    assert implicit["turns"]["gap_ratio"]["misses"] == [0, 1, 0, 0, 0, 0]
    # No breakpoint, no lifetime: the tracker's assumption does not stand in.
    assert sum(sum(unknown["turns"]["gap_ratio"][key]) for key in ("hits", "misses")) == 0
    assert _rows(unknown, "gap_ratio") == [0, 0, 0]
    assert (_rows(hour, "gap_ratio"), _rows(five, "gap_ratio")) == ([0, 0, 1], [0, 0, 4])


def test_the_gap_has_edges_either_side_of_the_one_hour_lifetime():
    """An hour and a few minutes idle is past a one-hour cache; just under an
    hour is not. One open bucket above 30 minutes could not tell them apart."""

    def idle(seconds):
        quiet = {"total_latency_ms": 0.0, "cache_read_tokens": 0}
        T.reset_conversations()
        return emit(
            turn_outcome(TurnObservation()),
            turn_outcome(TurnObservation(), **quiet),
            step=seconds,
        )["turns"]["gap"]

    assert idle(3_500.0)["edges_s"][-3:] == [3_300.0, 3_900.0, 7_200.0]
    assert idle(3_200.0)["misses"].index(1) == 6
    assert idle(3_500.0)["misses"].index(1) == 7
    assert idle(4_000.0)["misses"].index(1) == 8
    assert idle(9_000.0)["misses"].index(1) == 9


def test_the_shared_gap_runs_from_any_conversation_that_sent_the_same_segment():
    """Two conversations with the same model, system prompt and tools share
    the provider's cache of them. A different system prompt does not."""
    same = {"model": "m", "system_digest": 11, "tools_digest": 22}
    payload = emit(
        turn_outcome(TurnObservation(**same), conversation="a"),
        turn_outcome(
            TurnObservation(**same), conversation="b", cache_read_tokens=5, total_latency_ms=0.0
        ),
        turn_outcome(TurnObservation(**{**same, "system_digest": 12}), conversation="c"),
        turn_outcome(TurnObservation(), conversation="d"),
        step=45.0,
    )
    shared = payload["turns"]["shared_gap"]

    assert shared["hits"] == [0, 1, *[0] * 8]
    assert sum(shared["misses"]) == 0

    # A provider's cache is per organisation and per endpoint: the same
    # prompt under other credentials, or sent elsewhere, shares nothing.
    for apart in ({"tenant": "other"}, {"endpoint": "bedrock"}):
        T.reset_conversations()
        split = emit(
            turn_outcome(TurnObservation(**same), conversation="a"),
            turn_outcome(TurnObservation(**same, **apart), conversation="b"),
        )["turns"]["shared_gap"]
        assert sum(split["hits"]) + sum(split["misses"]) == 0, apart
    assert _rows(payload, "shared_gap") == [0, 0, 0, 2]


def test_a_partial_cache_read_is_told_from_a_full_one_and_from_none():
    def read(tokens):
        return turn_outcome(TurnObservation(expected_cached=10_000), cache_read_tokens=tokens)

    payload = emit(read(0), read(2_000), read(8_000), read(9_900), turn_outcome(TurnObservation()))
    turns = payload["turns"]

    assert turns["read_ratio"] == {"edges": [0.5, 0.95], "counts": [1, 1, 1, 1]}
    assert _rows(payload, "read_ratio") == [0, 1, 2, 3, 4]
    assert turns["hist"]["prefix_size"]["counts"] == [0, 0, 4, 0, 0, 0]
    assert _rows(payload, "prefix_size") == [0, 14, 14, 14, 14]


def test_a_cold_turn_names_the_first_thing_that_changed():
    base = {
        "model": "m",
        "endpoint": "anthropic",
        "system_digest": 1,
        "tools_digest": 2,
        "history": (1, 2),
        "assistant_index": 0,
    }

    def turn(**changed):
        return turn_outcome(TurnObservation(**{**base, **changed}))

    payload = emit(
        turn(),
        turn(),
        turn(endpoint="bedrock"),
        turn(model="n"),
        turn(tools_digest=3),
        turn(system_digest=4),
        turn(history=(1, 2, 3)),
        turn(history=(1, 9, 8, 7)),
        turn(history=(1,)),
        turn(history=()),
        turn(history=(5,)),
    )
    # Each change is measured against the turn before it, so undoing one is
    # itself a change: the events after the first are of the kind just undone.
    # A history that grew is not a change; one that no longer starts the same,
    # or got shorter, is. With no history on either side nothing is known.
    assert _rows(payload, "cold_event") == [0, 0, 1, 2, 3, 4, 5, 5, 5, 6, 6]
    events = {row["event"]: row["n"] for row in payload["turns"]["cold"]}
    assert events["first_turn"] == 1 and events["endpoint_changed"] == 2
    assert "none" not in events


def test_a_turn_after_a_skipped_one_reports_no_change_it_cannot_know():
    """A skipped turn leaves no record of what it was sent with. The turn
    after it must not read that blank as a changed endpoint or model."""
    sent = {"model": "m", "endpoint": "anthropic", "system_digest": 1, "tools_digest": 2}
    payload = emit(
        turn_outcome(None, skipped=True),
        turn_outcome(TurnObservation(**sent)),
        turn_outcome(None),
        turn_outcome(TurnObservation(**sent)),
        turn_outcome(TurnObservation(**{**sent, "model": "n"})),
    )

    assert _rows(payload, "cold_event") == [0, 0, 2]
    assert payload["turns"]["cold"] == [{"event": "model_switch", "n": 1}]


def test_a_failed_request_does_not_warm_the_shared_segment():
    same = {"model": "m", "system_digest": 11, "tools_digest": 22}

    def after(status_code):
        T.reset_conversations()
        shared = emit(
            turn_outcome(TurnObservation(**same), conversation="a", status_code=status_code),
            turn_outcome(TurnObservation(**same), conversation="b"),
        )["turns"]["shared_gap"]
        return sum(shared["hits"]) + sum(shared["misses"])

    assert (after(200), after(529), after(400)) == (1, 0, 0)


def test_no_time_of_day_and_no_reserved_field_is_sent():
    payload = emit(turn_outcome(TurnObservation()), start=7 * 3_600.0)

    assert "hour" not in payload["turns"]
    assert "pred_bucket" not in payload["turns"]["rows"]["fields"]
    assert payload["turns"]["rows"]["fields"].split(".")[-1] == "prefix_size"


def test_turns_are_counted_by_endpoint_kind():
    payload = emit(
        turn_outcome(TurnObservation(endpoint="anthropic")),
        turn_outcome(TurnObservation(endpoint="bedrock")),
        turn_outcome(TurnObservation(endpoint="acme.internal")),
    )
    turns = payload["turns"]

    assert turns["endpoint"] == [
        {"endpoint": "other", "n": 1},
        {"endpoint": "anthropic", "n": 1},
        {"endpoint": "bedrock", "n": 1},
    ]
    assert _rows(payload, "endpoint") == [0, 1, 2]


def test_the_gap_runs_from_when_the_provider_processed_the_turn_before():
    """A five-minute turn arrives at 1000 and streams for two minutes. The
    next arrives 400 s after it did and reads nothing: the cache had expired.
    Timed from the first one's completion it would be an early eviction."""
    same = {"ttl": "5m", "model": "m", "system_digest": 1, "tools_digest": 2}
    payload = emit(
        turn_outcome(TurnObservation(**same), total_latency_ms=120_000.0, ttfb_ms=1_000.0),
        turn_outcome(TurnObservation(**same), total_latency_ms=1_000.0, cache_read_tokens=0),
        start=1_120.0,
        step=281.0,
    )
    turns = payload["turns"]

    assert turns["gap_ratio"]["misses"] == [0, 0, 0, 0, 1, 0]  # 399 s over 300
    assert turns["gap_ratio"]["early"] == [0] * 6
    assert turns["gap"]["misses"].index(1) == 4
    assert turns["shared_gap"]["misses"].index(1) == 4


def test_a_failed_turn_leaves_the_clock_and_the_conversation_as_they_were():
    """The provider refused it: no cache was read or written, so the next
    turn is timed and compared against the turn before the failure."""
    sent = {"ttl": "5m", "model": "m", "endpoint": "anthropic", "system_digest": 1}
    quiet = {"total_latency_ms": 0.0, "cache_read_tokens": 0}

    def around(failure):
        T.reset_conversations()
        return emit(
            turn_outcome(TurnObservation(**sent), **quiet),
            failure,
            turn_outcome(TurnObservation(**sent), **quiet),
            step=200.0,
        )["turns"]

    described = around(turn_outcome(TurnObservation(**{**sent, "model": "n"}), status_code=529))
    undescribed = around(turn_outcome(None, status_code=400))

    for turns in (described, undescribed):
        assert turns["gap"]["misses"][4] == 1, "400 s since the turn that succeeded"
        assert turns["gap_ratio"]["early"] == [0] * 6
    # The failed turn went to another model and says so itself. The turn after
    # it is compared with the one that succeeded, and switched nothing.
    assert {row["event"]: row["n"] for row in described["cold"]} == {
        "first_turn": 1,
        "model_switch": 1,
    }
    assert [row["event"] for row in undescribed["cold"]] == ["first_turn"]


def test_a_failed_request_is_not_counted_as_a_cache_miss_or_an_early_eviction():
    """The provider refused or failed it, so it read and wrote no cache: it
    says nothing about whether the cache survived the gap before it."""
    sent = {"ttl": "5m", "model": "m", "endpoint": "anthropic", "system_digest": 1}
    quiet = {"total_latency_ms": 0.0, "cache_read_tokens": 0}

    def second(status_code):
        T.reset_conversations()
        return emit(
            turn_outcome(TurnObservation(**sent), **quiet),
            turn_outcome(TurnObservation(**sent), status_code=status_code, **quiet),
            step=10.0,
        )["turns"]

    succeeded = second(200)
    assert succeeded["gap_ratio"]["misses"][0] == 1
    assert succeeded["gap_ratio"]["early"][0] == 1
    assert sum(succeeded["gap"]["misses"]) == 1
    for status_code in (403, 503):
        turns = second(status_code)
        assert turns["gap_ratio"]["misses"] == [0] * 6, status_code
        assert turns["gap_ratio"]["early"] == [0] * 6, status_code
        assert sum(turns["gap"]["misses"]) == 0, status_code


def test_a_miss_after_a_skipped_turn_is_not_called_an_early_eviction():
    """Nothing is known of what the skipped turn sent, so nothing can be said
    to be unchanged."""

    def third(*between):
        T.reset_conversations()
        quiet = {"total_latency_ms": 0.0, "cache_read_tokens": 0}
        return emit(
            turn_outcome(TurnObservation(ttl="1h")),
            *between,
            turn_outcome(TurnObservation(ttl="1h"), **quiet),
        )["turns"]["gap_ratio"]

    assert third()["early"] == [1, 0, 0, 0, 0, 0]
    assert third(turn_outcome(None))["early"] == [0] * 6
    assert third(turn_outcome(None))["misses"] == [1, 0, 0, 0, 0, 0]


def test_a_prefill_replaced_by_its_reply_is_not_a_rewritten_history():
    def turn(history, assistant_index):
        return turn_outcome(TurnObservation(history=history, assistant_index=assistant_index))

    # The first request ends in an assistant prefill; the next carries the
    # whole reply in its place, then goes on.
    payload = emit(turn((1, 2, 3), 2), turn((1, 2, 9, 10), 2), turn((1, 2, 9, 10, 11, 12), 4))

    assert payload["turns"]["cold"] == [{"event": "first_turn", "n": 1}]


def test_conversations_that_open_with_the_same_prompt_keep_their_own_histories():
    """Parallel subagents share a first prompt, and so a key. Each is compared
    with its own history, and only a real rewrite is called one."""

    def turn(history, assistant_index=None):
        return turn_outcome(TurnObservation(history=history, assistant_index=assistant_index))

    payload = emit(
        turn((1,)),
        turn((1, 2, 3), 1),
        turn((1,)),  # a sibling opens
        turn((1, 7, 8), 1),
        turn((1, 2, 3, 4, 5), 3),
        turn((1, 7, 8, 9, 10), 3),
        turn((1, 2, 99, 100), 1),  # neither sibling's history
    )
    assert _rows(payload, "cold_event") == [0, 0, 0, 0, 0, 1, 5]

    emit(*(turn((1, 50 + index, 60 + index), 1) for index in range(3 * T.MAX_BRANCHES)))
    assert len(T._conversation("c1").tails) == T.MAX_BRANCHES


# ---------------------------------------------------------------------------
# sequences driven straight through the module
# ---------------------------------------------------------------------------


def _sequence(*steps):
    """Run `steps` against one conversation and return its statistics."""
    T.reset_conversations()
    stats = T.TurnStats()
    for step in steps:
        step(stats)
    return stats


def _fold(now, outcome=None, **observed):
    outcome = {"cache_read_tokens": 0, "total_latency_ms": 0.0, **(outcome or {})}

    def step(stats):
        T.fold_turn(
            stats,
            TurnObservation(**observed),
            conversation="c",
            now=now,
            kind="p",
            harness="",
            get=lambda name, default=None: outcome.get(name, default),
        )

    return step


def _skip(now, **how):
    return lambda stats: T.skip_turn(stats, conversation="c", now=now, **how)


def test_a_first_turn_answered_from_the_response_cache_gives_the_next_no_gap():
    """The provider has not seen the conversation yet, so there is nothing to
    time the next turn from: no gap, no gap ratio, no shared gap."""
    stats = _sequence(
        _skip(10_000.0, by_design=True, kind="c"),
        _fold(10_020.0, ttl="5m", model="a", system_digest=1),
    )

    assert sum(stats.gap_hits) + sum(stats.gap_misses) == 0
    assert stats.gap_ratio == [[0] * 6, [0] * 6, [0] * 6]
    assert sum(stats.shared_hits) + sum(stats.shared_misses) == 0
    assert stats.cold[T.COLD_EVENTS.index("first_turn")] == 1
    assert stats.payload()["rows"]["data"][0].split(".")[T.ROW_FIELDS.index("gap")] == "0"


def test_a_model_switch_after_a_dropped_capture_is_not_an_early_eviction():
    """What the dropped turn was sent with is not known, so the turn after it
    reports no cold event, and its miss is not an early eviction either."""
    stats = _sequence(
        _fold(10_000.0, ttl="5m", model="a"),
        _skip(10_010.0),
        _fold(10_020.0, ttl="5m", model="b"),
    )

    assert stats.dropped == 1
    assert stats.gap_ratio[1] == [1, 0, 0, 0, 0, 0], "the miss is still counted"
    assert stats.gap_ratio[2] == [0] * 6, "but not as early"
    assert stats.cold == [1, 1, 0, 0, 0, 0, 0], "first_turn, then no event"


def test_a_long_stream_completing_last_does_not_turn_the_cache_clocks_back():
    """Two overlapping requests: B arrives at 10300 and refreshes the cache at
    10310; A arrived at 10000, refreshed it at 10010, and completes after B.
    The next request arrives at 10420, 110 s after the newest refresh."""
    same = {"ttl": "5m", "model": "m", "system_digest": 1, "tools_digest": 2}
    stats = _sequence(
        _fold(10_320.0, {"total_latency_ms": 20_000.0, "ttfb_ms": 10_000.0}, **same),
        _fold(10_400.0, {"total_latency_ms": 400_000.0, "ttfb_ms": 10_000.0}, **same),
        _fold(10_420.0, **same),
    )

    in_60_to_120_s = T.TURN_GAP_EDGES_S.index(120.0)
    assert stats.gap_misses[in_60_to_120_s] == 1
    assert stats.shared_misses[in_60_to_120_s] == 1


@pytest.mark.parametrize("described", [True, False], ids=["described", "dropped"])
def test_a_long_stream_completing_last_moves_the_clock_alike_described_or_dropped(described):
    """The overlap above with A's read dropped: A's clock is its refresh at
    10010, older than B's at 10310, so the next request still sees 110 s."""
    same = {"ttl": "5m", "model": "m", "system_digest": 1, "tools_digest": 2}
    timings = {"total_latency_ms": 400_000.0, "ttfb_ms": 10_000.0}
    long_a = (
        _fold(10_400.0, timings, **same)
        if described
        else lambda stats: T.skip_turn(
            stats,
            conversation="c",
            now=10_400.0,
            get=lambda name, default=None: timings.get(name, default),
        )
    )
    stats = _sequence(
        _fold(10_320.0, {"total_latency_ms": 20_000.0, "ttfb_ms": 10_000.0}, **same),
        long_a,
        _fold(10_420.0, **same),
    )

    assert stats.gap_misses[T.TURN_GAP_EDGES_S.index(120.0)] == 1


def test_a_long_stream_completing_last_does_not_replace_what_the_newer_refresh_was_sent_with():
    """B (model new) refreshes the cache at 10310; A (model old) refreshed it
    at 10010 and completes after B. C (model new) arrives at 10420 and reads
    nothing: compared with B, nothing changed, so it is an early eviction."""
    same = {"ttl": "5m", "system_digest": 1, "tools_digest": 2}
    stats = _sequence(
        _fold(10_320.0, {"total_latency_ms": 20_000.0, "ttfb_ms": 10_000.0}, model="new", **same),
        _fold(10_400.0, {"total_latency_ms": 400_000.0, "ttfb_ms": 10_000.0}, model="old", **same),
        _fold(10_420.0, model="new", **same),
    )

    assert stats.cold == [1, 2, 0, 0, 0, 0, 0], "A arrived before B refreshed: it switched nothing"
    assert sum(stats.gap_ratio[2]) == 1


def test_a_long_stream_completing_last_after_a_dropped_capture_is_not_an_early_eviction():
    """A dropped capture at 10320 is the newest refresh; A refreshed the cache
    at 10010 and completes after it. What the newest refresh was sent with is
    not known, so C's miss at 10420 is not an early eviction."""
    same = {"ttl": "5m", "model": "old", "system_digest": 1, "tools_digest": 2}
    stats = _sequence(
        _fold(10_000.0, **same),
        _skip(10_320.0),
        _fold(10_400.0, {"total_latency_ms": 400_000.0, "ttfb_ms": 10_000.0}, **same),
    )
    misses, early = sum(stats.gap_ratio[1]), list(stats.gap_ratio[2])
    _fold(10_420.0, **same)(stats)

    assert sum(stats.gap_ratio[1]) == misses + 1, "C's miss is still counted"
    assert stats.gap_ratio[2] == early, "but not as early"


@pytest.mark.parametrize("a_completes", [10_020.0, 10_400.0])
def test_a_long_stream_completing_last_does_not_restore_the_history_a_newer_turn_extended(
    a_completes,
):
    """A refreshes the cache at 10010 with history (11, 22); B refreshes it at
    10310 carrying A's history and more. C at 10420 starts with A's history
    but not B's, which rewrote what B left: whether A completes before or after
    B, C is a rewritten history and not an early eviction."""
    same = {"ttl": "5m", "model": "m", "system_digest": 1, "assistant_index": 0}
    a = _fold(
        a_completes,
        {"total_latency_ms": (a_completes - 10_000.0) * 1000, "ttfb_ms": 10_000.0},
        history=(11, 22),
        **same,
    )
    b = _fold(
        10_320.0,
        {"total_latency_ms": 20_000.0, "ttfb_ms": 10_000.0},
        history=(11, 22, 33, 44),
        **same,
    )
    # Folded in completion order.
    stats = _sequence(*([a, b] if a_completes < 10_320.0 else [b, a]))
    rewritten = T.COLD_EVENTS.index("history_rewritten")
    before = (stats.cold[rewritten], list(stats.gap_ratio[2]))
    _fold(10_420.0, history=(11, 22, 55, 66, 77, 88), **same)(stats)

    assert stats.cold[rewritten] == before[0] + 1, "C rewrote B's history"
    assert stats.gap_ratio[2] == before[1], "so its miss is not an early eviction"


@pytest.mark.parametrize("a_completes", [10_120.0, 10_240.0])
def test_a_late_completion_is_kept_when_only_an_older_refresh_extended_it(a_completes):
    """X carried (11, 22, 33, 44) at refresh 10010; A sends (11, 22) at refresh
    10110; B, another branch, refreshes at 10210. X's tail predates A and B
    never extended it, so whether A completes before or after B, C continuing
    A's history is not a rewrite, and its miss within the TTL is early."""
    same = {"ttl": "5m", "model": "m", "system_digest": 1, "assistant_index": 0}
    timing = {"total_latency_ms": 20_000.0, "ttfb_ms": 10_000.0}
    x = _fold(10_020.0, timing, history=(11, 22, 33, 44), **same)
    a = _fold(
        a_completes,
        {"total_latency_ms": (a_completes - 10_100.0) * 1000, "ttfb_ms": 10_000.0},
        history=(11, 22),
        **same,
    )
    b = _fold(10_220.0, timing, history=(11, 99, 77, 88), **same)
    # Folded in completion order.
    stats = _sequence(x, *([a, b] if a_completes < 10_220.0 else [b, a]))
    rewritten = T.COLD_EVENTS.index("history_rewritten")
    before = (stats.cold[rewritten], sum(stats.gap_ratio[2]))
    _fold(10_260.0, history=(11, 22, 55, 66), **same)(stats)

    assert stats.cold[rewritten] == before[0], "C continues A's history"
    assert sum(stats.gap_ratio[2]) == before[1] + 1, "so its miss is an early eviction"


def test_a_long_stream_completing_last_keeps_a_branch_no_newer_turn_extended():
    """A sibling sharing the key completes after a newer turn of another
    branch: its history is still one the next turn may continue."""
    same = {"ttl": "5m", "model": "m", "system_digest": 1, "assistant_index": 0}
    stats = _sequence(
        _fold(
            10_320.0,
            {"total_latency_ms": 20_000.0, "ttfb_ms": 10_000.0},
            history=(11, 22, 33, 44),
            **same,
        ),
        _fold(
            10_400.0, {"total_latency_ms": 400_000.0, "ttfb_ms": 10_000.0}, history=(11, 99), **same
        ),
    )
    rewritten = T.COLD_EVENTS.index("history_rewritten")
    before = stats.cold[rewritten]
    _fold(10_420.0, history=(11, 99, 55, 66), **same)(stats)

    assert stats.cold[rewritten] == before, "C continues the sibling's history"


@pytest.mark.parametrize("a_completes", [10_120.0, 10_240.0])
def test_a_late_completion_does_not_remove_a_newer_shorter_history(a_completes):
    """A sends (11, 22, 33, 44) at refresh 10110; B sends (11, 22) at refresh
    10210. B is newer, so whether A completes before or after B, C continuing
    B's history at 10260 is not a rewrite, and its miss within the TTL is
    early."""
    same = {"ttl": "5m", "model": "m", "system_digest": 1, "assistant_index": 0}
    a = _fold(
        a_completes,
        {"total_latency_ms": (a_completes - 10_100.0) * 1000, "ttfb_ms": 10_000.0},
        history=(11, 22, 33, 44),
        **same,
    )
    b = _fold(
        10_220.0, {"total_latency_ms": 20_000.0, "ttfb_ms": 10_000.0}, history=(11, 22), **same
    )
    # Folded in completion order.
    stats = _sequence(*([a, b] if a_completes < 10_220.0 else [b, a]))
    rewritten = T.COLD_EVENTS.index("history_rewritten")
    before = (stats.cold[rewritten], sum(stats.gap_ratio[2]))
    _fold(10_260.0, history=(11, 22, 55, 66), **same)(stats)

    assert stats.cold[rewritten] == before[0], "C continues B's history"
    assert sum(stats.gap_ratio[2]) == before[1] + 1, "so its miss is an early eviction"


# Turns as (refresh time, history, assistant index), then the next turn's
# histories with whether each is a rewrite. Only refresh times may decide.
_HISTORY_SCENARIOS = {
    "a newer turn extended the older": (
        [(10_010.0, (11, 22), 0), (10_310.0, (11, 22, 33, 44), 0)],
        {(11, 22, 55, 66): True, (11, 22, 33, 44, 55): False},
    ),
    "only an older turn extended a branch": (
        [(10_010.0, (11, 22, 33, 44), 0), (10_110.0, (11, 22), 0), (10_210.0, (11, 99, 77, 88), 0)],
        {(11, 22, 55, 66): False, (11, 99, 77, 88, 1): False, (11, 99, 55): True},
    ),
    "a newer turn is shorter than the older": (
        [(10_110.0, (11, 22, 33, 44), 0), (10_210.0, (11, 22), 0)],
        {(11, 22, 55, 66): False, (11, 22, 33, 44, 55): False, (11, 55): True},
    ),
    "siblings share the key": (
        [(10_010.0, (11, 99), 0), (10_310.0, (11, 22, 33, 44), 0)],
        {(11, 99, 55, 66): False, (11, 22, 33, 44, 1): False, (11, 22, 1): True},
    ),
    "the same history refreshed twice": (
        [(10_010.0, (11, 22), 0), (10_110.0, (11, 22), 0), (10_210.0, (11, 22, 33), 0)],
        {(11, 22, 44): True, (11, 22, 33, 1): False},
    ),
    "a chain grown by every turn": (
        [(10_010.0, (11,), None), (10_110.0, (11, 22), 0), (10_210.0, (11, 22, 33, 44), 0)],
        {(11, 22, 55): True, (11, 22, 33, 44, 55): False},
    ),
    "a prefill and the history it began": (
        [(10_010.0, (11, 22, 33), 0), (10_110.0, (11, 22, 33), 2), (10_210.0, (11, 77), 0)],
        {(11, 22, 33, 1): False, (11, 22, 44): False, (11, 77, 1): False, (11, 55): True},
    ),
    "two turns refreshed at the same time": (
        [(10_110.0, (11, 22), 0), (10_110.0, (11, 22, 33, 44), 0), (10_210.0, (11, 66), 0)],
        {(11, 22, 55): True, (11, 22, 33, 44, 1): False, (11, 66, 1): False},
    ),
}


def _next_turn_after(turns, order, history):
    """(rewritten, early eviction) of the turn after `turns`, folded in `order`."""
    same = {"ttl": "5m", "model": "m", "system_digest": 1}
    last = max(refreshed for refreshed, _, _ in turns)
    steps = []
    for position, index in enumerate(order):
        refreshed, carried, assistant = turns[index]
        completes = last + 1.0 + position
        steps.append(
            _fold(
                completes,
                {"total_latency_ms": (completes - refreshed + 1.0) * 1000, "ttfb_ms": 1_000.0},
                history=carried,
                assistant_index=assistant,
                **same,
            )
        )
    stats = _sequence(*steps)
    rewritten = T.COLD_EVENTS.index("history_rewritten")
    before = (stats.cold[rewritten], sum(stats.gap_ratio[2]))
    _fold(last + 50.0, history=history, assistant_index=0, **same)(stats)
    return (stats.cold[rewritten] - before[0], sum(stats.gap_ratio[2]) - before[1])


@pytest.mark.parametrize("scenario", sorted(_HISTORY_SCENARIOS))
def test_the_next_turn_does_not_depend_on_the_order_turns_completed_in(scenario):
    """A late completion may add an older branch, but never removes or
    overrides one refreshed after it."""
    turns, probes = _HISTORY_SCENARIOS[scenario]
    for history, is_rewrite in probes.items():
        expected = (1, 0) if is_rewrite else (0, 1)
        for order in itertools.permutations(range(len(turns))):
            assert _next_turn_after(turns, order, history) == expected, (history, order)


def _overlapping_pair(a_completes):
    """A arrives at 10000 and B, of the same conversation and segment, at
    10400; each refreshes the cache 10 s after it arrived and reads nothing.
    Folded in completion order."""
    same = {"ttl": "5m", "model": "m", "system_digest": 1}
    a = _fold(
        a_completes,
        {"total_latency_ms": (a_completes - 10_000.0) * 1000, "ttfb_ms": 10_000.0},
        **same,
    )
    b = _fold(10_420.0, {"total_latency_ms": 20_000.0, "ttfb_ms": 10_000.0}, **same)
    return same, _sequence(*([a, b] if a_completes < 10_420.0 else [b, a]))


def test_overlapping_turns_completing_in_order_time_the_later_from_the_earlier():
    _, stats = _overlapping_pair(a_completes=10_020.0)

    assert stats.gap_ratio[1] == [0, 0, 0, 0, 1, 0], "390 s over a 300 s lifetime: expired"
    assert stats.gap_ratio[2] == [0] * 6
    assert stats.shared_misses[T.bucket(T.TURN_GAP_EDGES_S, 390.0)] == 1
    assert sum(stats.gap_misses) == sum(stats.shared_misses) == 1, "A has nothing before it"


def test_a_turn_is_never_timed_from_a_refresh_after_it_arrived():
    """A, the first request, completes after B did: it cannot have used B's
    refresh at 10410, so it has no gap. The next turn is still timed from it."""
    same, stats = _overlapping_pair(a_completes=10_500.0)

    assert sum(stats.gap_misses) == sum(stats.shared_misses) == 0
    assert stats.gap_ratio == [[0] * 6, [0] * 6, [0] * 6]
    assert stats.cold[T.COLD_EVENTS.index("first_turn")] == 2

    _fold(10_510.0, **same)(stats)
    in_60_to_120_s = T.TURN_GAP_EDGES_S.index(120.0)
    assert stats.gap_misses[in_60_to_120_s] == 1, "100 s since B's refresh, the newest"
    assert stats.shared_misses[in_60_to_120_s] == 1


def test_an_overlapped_turn_is_timed_and_compared_with_the_newest_refresh_before_it():
    """X refreshed at 10010 under model old. A (model old) arrives at 10100, B
    (model new) at 10200 and completes first: A follows X, 90 s on, and
    switched nothing."""
    same = {"ttl": "5m", "system_digest": 1}
    timing = {"total_latency_ms": 20_000.0, "ttfb_ms": 10_000.0}
    stats = _sequence(
        _fold(10_020.0, timing, model="old", **same),
        _fold(10_220.0, timing, model="new", **same),
        _fold(10_300.0, {"total_latency_ms": 200_000.0, "ttfb_ms": 10_000.0}, model="old", **same),
    )

    assert stats.gap_misses[T.TURN_GAP_EDGES_S.index(120.0)] == 1
    assert stats.shared_misses[T.TURN_GAP_EDGES_S.index(120.0)] == 1
    assert stats.cold[T.COLD_EVENTS.index("model_switch")] == 1, "only B switched"
    assert sum(stats.gap_ratio[2]) == 1, "A's miss, unchanged and within the lifetime"


def test_an_overlapped_turn_whose_history_was_since_replaced_is_not_called_a_rewrite():
    """X carried (11, 22); B extended it, refreshed after A arrived and
    completed first. What A grew from is no longer known: no rewrite, and no
    early eviction either."""
    same = {"ttl": "5m", "model": "m", "system_digest": 1, "assistant_index": 0}
    timing = {"total_latency_ms": 20_000.0, "ttfb_ms": 10_000.0}
    stats = _sequence(
        _fold(10_020.0, timing, history=(11, 22), **same),
        _fold(10_220.0, timing, history=(11, 22, 33, 44), **same),
    )
    before = (list(stats.cold), list(stats.gap_ratio[2]))
    _fold(
        10_300.0,
        {"total_latency_ms": 200_000.0, "ttfb_ms": 10_000.0},
        history=(11, 22, 55, 66),
        **same,
    )(stats)

    assert stats.cold[1:] == before[0][1:], "no event is claimed"
    assert stats.gap_ratio[2] == before[1]


def test_a_history_only_a_later_refresh_carried_does_not_make_a_miss_an_early_eviction():
    """X carried (11, 22). B rewrote it to (77, 88) at 10110. A, the same
    request sent again, arrived at 10105 and completes last: only B's refresh,
    after it arrived, carried its history, so nothing shows it unchanged."""
    same = {"ttl": "5m", "model": "m", "system_digest": 1, "assistant_index": 0}
    timing = {"total_latency_ms": 20_000.0, "ttfb_ms": 10_000.0}
    stats = _sequence(
        _fold(10_020.0, timing, history=(11, 22), **same),
        _fold(10_120.0, timing, history=(77, 88), **same),
        _fold(
            10_200.0,
            {"total_latency_ms": 95_000.0, "ttfb_ms": 10_000.0},
            history=(77, 88),
            **same,
        ),
    )

    assert stats.cold[T.COLD_EVENTS.index("history_rewritten")] == 1, "only B's is known"
    assert stats.gap_ratio[2] == [0] * 6


def test_a_turn_older_than_every_refresh_kept_has_no_gap_and_no_event():
    """The refreshes kept are bounded. Past that, what came before a long
    request is unknown, which is not to say nothing did."""
    same = {"ttl": "5m", "model": "m", "system_digest": 1}
    stats = _sequence(*(_fold(10_100.0 + index, **same) for index in range(T.MAX_REFRESHES + 1)))
    before = (list(stats.cold), sum(stats.gap_misses), sum(stats.shared_misses))
    _fold(10_200.0, {"total_latency_ms": 200_000.0, "ttfb_ms": 10_000.0}, **same)(stats)

    assert stats.cold[1:] == before[0][1:]
    assert (sum(stats.gap_misses), sum(stats.shared_misses)) == before[1:]
    assert len(T._conversation("c").refreshes) == T.MAX_REFRESHES
