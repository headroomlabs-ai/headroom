"""Beacon `conversations`: main vs helper (sub-agent) turns, tokens and shape.

The section exists to answer how much of a session's traffic sub-agents carry
and how large each one's opening context is. A wrong answer here is worse than
none, so these hold the three things a reader relies on: a helper is only ever
one the harness named, the rows add back up to the session, and nothing that
identifies a conversation reaches the payload.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from headroom.telemetry import session as S

SESSION = "be731843-fbeb-426d-959c-dc3ec3382682"
HELPER_A = "a625b241250efafc5"
HELPER_B = "a99c4d95f06526c97"
MAIN = (SESSION, "")


class Turn:
    """A RequestOutcome stand-in with only what the section reads."""

    provider = "anthropic"
    model = "claude-haiku-4-5"
    client = "claude-code"
    status_code = 200
    cache_inferred = False
    conversation_key: str | None = None

    def __init__(self, *, msgs: int, uncached: int, read: int = 0, write: int = 0, **extra: Any):
        self.num_messages = msgs
        self.uncached_input_tokens = uncached
        self.cache_read_tokens = read
        self.cache_write_tokens = write
        self.original_tokens = uncached + read + write
        self.output_tokens = 10
        for name, value in extra.items():
            setattr(self, name, value)


def emit(*turns: tuple[Any, tuple[str, str] | None], step: float = 5.0) -> dict[str, Any]:
    """Fold (outcome, harness ids) pairs into one session; return its final row."""
    rows: list[dict[str, Any]] = []
    aggregator = S.SessionAggregator(rows.append)
    for index, (outcome, agent) in enumerate(turns):
        aggregator.record(outcome, now=1000.0 + index * step, agent=agent)
    aggregator.flush_all()
    return rows[-1]


def by_role(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["role"]: row for row in payload["conversations"]["by_role"]}


def bucket(edges: list[float], counts: list[int]) -> dict[str, int]:
    """Histogram as {"<upper edge": count}, non-empty buckets only."""
    labels = [f"<{int(edge)}" for edge in edges] + ["rest"]
    return {label: count for label, count in zip(labels, counts, strict=True) if count}


def test_a_session_with_no_helpers_is_one_main_conversation():
    payload = emit(
        (Turn(msgs=2, uncached=43_000), MAIN),
        (Turn(msgs=5, uncached=10, read=43_000), MAIN),
        (Turn(msgs=8, uncached=10, read=44_000), MAIN),
    )
    section = payload["conversations"]
    assert list(by_role(payload)) == ["main"]
    main = by_role(payload)["main"]
    assert (main["conversations"], main["n"], main["started_alongside"]) == (1, 3, 0)
    assert bucket(section["call_edges"], main["calls"]) == {"<6": 1}
    assert bucket(section["start_token_edges"], main["start_tokens"]) == {"<64000": 1}
    assert main["start_tokens_sum"] == 43_000
    assert (section["untracked_turns"], section["truncated"]) == (0, False)


def test_helpers_are_counted_apart_and_the_rows_add_up_to_the_session():
    """One main conversation dispatching two sub-agents, as Claude Code sends it:
    one session id throughout, and an agent id on each sub-agent's requests."""
    payload = emit(
        (Turn(msgs=2, uncached=8, write=43_000), MAIN),
        (Turn(msgs=2, uncached=8, read=30_000, write=11_000), (SESSION, HELPER_A)),
        (Turn(msgs=2, uncached=8, read=41_000), (SESSION, HELPER_B)),
        (Turn(msgs=5, uncached=8, read=41_000), (SESSION, HELPER_B)),
        (Turn(msgs=5, uncached=8, read=43_000, write=900), MAIN),
    )
    section = payload["conversations"]
    rows = by_role(payload)
    assert {role: row["conversations"] for role, row in rows.items()} == {"helper": 2, "main": 1}
    assert {role: row["n"] for role, row in rows.items()} == {"helper": 3, "main": 2}
    helper = rows["helper"]
    assert helper["cache_read"] == 30_000 + 41_000 + 41_000
    assert helper["cache_write"] == 11_000
    assert helper["started_alongside"] == 2
    assert bucket(section["call_edges"], helper["calls"]) == {"<2": 1, "<6": 1}
    # Opening size is the whole prompt as the provider counted it, per helper.
    assert bucket(section["start_token_edges"], helper["start_tokens"]) == {"<64000": 2}
    assert helper["start_tokens_sum"] == 41_008 + 41_008

    assert sum(row["n"] for row in rows.values()) == payload["session"]["turns"]
    for column in ("original", "output", "cache_read", "cache_write", "uncached"):
        assert sum(row[column] for row in rows.values()) == payload["tokens"][column], column


def test_a_harness_that_does_not_say_is_unknown_never_helper():
    """Two overlapping conversations from a harness with no sub-agent signal look
    exactly like a parent and its helper. They are reported as overlap, not as
    helpers."""
    payload = emit(
        (Turn(msgs=1, uncached=5_000, client="codex", conversation_key="openai-chat:aa"), None),
        (Turn(msgs=1, uncached=900, client="codex", conversation_key="openai-chat:bb"), None),
        (Turn(msgs=3, uncached=6_000, client="codex", conversation_key="openai-chat:aa"), None),
        # No conversation identity at all: still a turn, belongs to no conversation.
        (Turn(msgs=1, uncached=700, client=None), None),
    )
    rows = by_role(payload)
    assert list(rows) == ["unknown"]
    unknown = rows["unknown"]
    assert (unknown["conversations"], unknown["n"], unknown["started_alongside"]) == (2, 4, 1)
    assert sum(unknown["calls"]) == 2
    assert payload["conversations"]["unkeyed_turns"] == 1


def test_past_the_cap_turns_still_count_and_the_gap_is_reported(monkeypatch):
    monkeypatch.setattr(S, "MAX_TRACKED_CONVERSATIONS", 2)
    payload = emit(
        (Turn(msgs=2, uncached=40_000), MAIN),
        (Turn(msgs=2, uncached=10_000), (SESSION, HELPER_A)),
        (Turn(msgs=2, uncached=10_000), (SESSION, HELPER_B)),
        (Turn(msgs=5, uncached=10_000), (SESSION, HELPER_B)),
    )
    section = payload["conversations"]
    helper = by_role(payload)["helper"]
    assert (helper["conversations"], helper["n"], helper["uncached"]) == (1, 3, 30_000)
    assert (section["untracked_turns"], section["truncated"]) == (2, True)


def test_opening_size_skips_side_requests_and_conversations_joined_midway():
    """The harness's own small side request can arrive first under the same ids,
    and a conversation can already be long when this process first sees it.
    Neither is its opening context."""
    payload = emit(
        (Turn(msgs=1, uncached=300), MAIN),  # a title request
        (Turn(msgs=2, uncached=8, write=52_000), MAIN),  # the conversation proper
        (Turn(msgs=40, uncached=8, read=90_000), ("another-session", "")),  # resumed
        (Turn(msgs=2, uncached=20_000, status_code=529), ("third-session", "")),  # refused
        (Turn(msgs=5, uncached=8, read=52_000), MAIN),
        (Turn(msgs=1, uncached=70_000), MAIN),  # a later side request, or after compaction
    )
    section = payload["conversations"]
    main = by_role(payload)["main"]
    assert main["conversations"] == 3
    assert bucket(section["start_token_edges"], main["start_tokens"]) == {"<64000": 1}
    assert main["start_tokens_sum"] == 52_008


def test_no_id_reaches_the_payload_or_the_wire():
    payload = emit(
        (Turn(msgs=2, uncached=40_000, conversation_key="anthropic:5f3a9c1e77d2b604"), MAIN),
        (Turn(msgs=2, uncached=10_000), (SESSION, HELPER_A)),
        (Turn(msgs=1, uncached=10_000, conversation_key="openai-chat:c0ffee1234567890"), None),
    )
    wire = json.dumps(S.build_otlp_logs(payload, {}))
    for secret in (SESSION, HELPER_A, "5f3a9c1e77d2b604", "c0ffee1234567890"):
        assert secret not in json.dumps(payload)
        assert secret not in wire
    # Every leaf of the section is a number, a boolean or one of three role names.
    leaves: list[Any] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        else:
            leaves.append(value)

    walk(payload["conversations"])
    assert {leaf for leaf in leaves if isinstance(leaf, str)} == {"main", "helper", "unknown"}
    assert all(isinstance(leaf, (int, float, bool, str)) for leaf in leaves)


@pytest.fixture
def live_aggregator(monkeypatch):
    rows: list[dict[str, Any]] = []
    monkeypatch.setenv("HEADROOM_BEACON", "on")
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
    monkeypatch.delenv("HEADROOM_TELEMETRY", raising=False)
    aggregator = S.SessionAggregator(rows.append)
    monkeypatch.setattr(S, "_aggregator", aggregator)
    yield aggregator, rows
    S.record_request_agent(None, None)


def test_the_ids_noted_for_a_request_classify_its_outcome(live_aggregator):
    """The proxy notes the harness's headers when a request arrives and folds
    its outcome later; a request without them must not inherit the last one's."""
    aggregator, rows = live_aggregator
    S.record_request_agent(SESSION, HELPER_A)
    S.record_outcome(Turn(msgs=2, uncached=10_000))
    S.record_request_agent(SESSION, None)
    S.record_outcome(Turn(msgs=2, uncached=40_000))
    S.record_request_agent(None, None)
    S.record_outcome(Turn(msgs=1, uncached=500, client=None))
    aggregator.flush_all()
    assert {role: row["n"] for role, row in by_role(rows[-1]).items()} == {
        "helper": 1,
        "main": 1,
        "unknown": 1,
    }


def test_a_turn_the_proxy_continued_is_not_an_opening_sample_and_counts_every_call():
    """The proxy can answer a retrieval itself and ask the model again inside one
    turn. That turn's usage is the sum of both requests: not an opening size,
    and two model calls."""
    payload = emit(
        (Turn(msgs=2, uncached=77_000, tags={"continuation_rounds": 1}), (SESSION, HELPER_A)),
        (Turn(msgs=2, uncached=35_000), (SESSION, HELPER_B)),
    )
    section = payload["conversations"]
    helper = by_role(payload)["helper"]
    assert helper["start_tokens_sum"] == 35_000
    assert bucket(section["start_token_edges"], helper["start_tokens"]) == {"<64000": 1}
    assert bucket(section["call_edges"], helper["calls"]) == {"<2": 1, "<6": 1}


def test_a_reply_from_the_response_cache_is_not_a_model_call():
    payload = emit(
        (Turn(msgs=2, uncached=30_000), MAIN),
        (Turn(msgs=2, uncached=0, from_response_cache=True), MAIN),
        (Turn(msgs=2, uncached=0, from_response_cache=True), ("cached-only-session", "")),
    )
    section = payload["conversations"]
    main = by_role(payload)["main"]
    assert (main["conversations"], main["n"]) == (2, 3)
    assert bucket(section["call_edges"], main["calls"]) == {"<2": 1}


def test_a_conversation_first_seen_midway_is_not_a_start():
    """A new beacon session, or an expired cache tracker handing a chat a new key,
    makes a running conversation look new. It is counted as joined mid-way, and
    never as one that started alongside another."""
    payload = emit(
        (Turn(msgs=1, uncached=5_000, conversation_key="openai-chat:aa"), None),
        (Turn(msgs=3, uncached=6_000, conversation_key="openai-chat:aa"), None),
        # The same chat after its tracker expired: a new key, history attached.
        (Turn(msgs=5, uncached=7_000, conversation_key="openai-chat:bb"), None),
        (Turn(msgs=40, uncached=90_000), MAIN),  # a resumed Claude Code chat
    )
    rows = by_role(payload)
    unknown, main = rows["unknown"], rows["main"]
    assert (unknown["conversations"], unknown["joined_midway"]) == (2, 1)
    assert (main["conversations"], main["joined_midway"]) == (1, 1)
    assert (unknown["started_alongside"], main["started_alongside"]) == (0, 0)
