"""Regression for #709: proactive expansion must age by conversation turns.

Every request re-sends the whole history, and the handler re-tracks every CCR
marker in it. That re-tracking used to overwrite the context's turn number and
timestamp with the current ones, so a compression that stayed in the history
never aged: the 300 s wall-clock gate could not fire, and a context from many
turns back kept being re-injected whenever a later query shared keywords with
it. The tracker now keeps the turn and time a context was first tracked, and
also drops contexts more than ``max_turn_distance`` compressing turns old.
"""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")

from headroom.ccr.context_tracker import ContextTracker, ContextTrackerConfig
from headroom.proxy.server import ProxyConfig, create_app
from tests.test_ccr_expansion_conversation_scope import (
    _EXPANSION_TAG,
    _LEAD_QUERY,
    _forwarded_blob,
    _forwarded_request,
    _track_lead_compression,
)

_SAMPLE = '["src/auth/middleware.py", "src/auth/session.py", "src/auth/login.py"]'
_QUERY = "fix the auth middleware session handling"


def _track(tracker: ContextTracker, turn: int, hash_key: str = "h1") -> None:
    tracker.track_compression(
        hash_key=hash_key,
        turn_number=turn,
        tool_name="Bash",
        original_count=100,
        compressed_count=10,
        workspace_key="ws",
        query_context="list auth middleware files",
        sample_content=_SAMPLE,
    )


def _track_at(
    tracker: ContextTracker, turn: int, occurrences: list[str], workspace: str = "ws"
) -> None:
    tracker.track_compression(
        hash_key="h1",
        turn_number=turn,
        tool_name="Bash",
        original_count=100,
        compressed_count=10,
        workspace_key=workspace,
        query_context="list auth middleware files",
        sample_content=_SAMPLE,
        occurrence_keys=occurrences,
    )


def _analyze(tracker: ContextTracker, turn: int) -> list[str]:
    return [rec.hash_key for rec in tracker.analyze_query(_QUERY, turn, workspace_key="ws")]


def test_retracking_keeps_the_turn_and_time_first_seen(monkeypatch) -> None:
    clock = iter([1000.0, 1250.0])
    monkeypatch.setattr("headroom.ccr.context_tracker.time.time", lambda: next(clock))
    tracker = ContextTracker()

    _track(tracker, 1)
    _track(tracker, 7)

    ctx = tracker._contexts["h1"]
    assert ctx.turn_number == 1
    assert ctx.timestamp == 1000.0


def test_context_still_in_history_expires_after_max_age(monkeypatch) -> None:
    now = {"t": 1000.0}
    monkeypatch.setattr("headroom.ccr.context_tracker.time.time", lambda: now["t"])
    tracker = ContextTracker(ContextTrackerConfig(max_turn_distance=0))

    _track(tracker, 1)
    assert _analyze(tracker, 1) == ["h1"]
    # Re-sent with the history on every later request, as the handler does.
    for turn in range(2, 6):
        now["t"] += 100.0
        _track(tracker, turn)

    assert _analyze(tracker, 5) == []  # first tracked 400 s ago


def test_context_many_turns_back_is_not_expanded() -> None:
    tracker = ContextTracker()

    for turn in range(1, 13):
        _track(tracker, turn)  # still in the history on every request

    assert _analyze(tracker, 12) == []


def test_context_within_turn_distance_is_still_expanded() -> None:
    tracker = ContextTracker()

    for turn in range(1, 5):
        _track(tracker, turn)

    assert _analyze(tracker, 4) == ["h1"]


def test_turn_distance_lowers_relevance_before_the_cutoff() -> None:
    tracker = ContextTracker()
    _track(tracker, 1)
    near = tracker.analyze_query(_QUERY, 1, workspace_key="ws")[0].relevance_score
    far = tracker.analyze_query(_QUERY, 8, workspace_key="ws")
    assert not far or far[0].relevance_score < near


def test_zero_turn_distance_disables_the_turn_gate() -> None:
    tracker = ContextTracker(ContextTrackerConfig(max_turn_distance=0))
    _track(tracker, 1)

    assert _analyze(tracker, 500) == ["h1"]


def test_proxy_config_sets_the_turn_distance() -> None:
    config = ProxyConfig(ccr_context_tracking=True, ccr_max_turn_distance=3)
    app = create_app(config)
    assert app.state.proxy.ccr_context_tracker.config.max_turn_distance == 3


def _history(hash_key: str, query: str, tool_use_id: str = "t1") -> list[dict]:
    return [
        {"role": "user", "content": _LEAD_QUERY},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": tool_use_id, "name": "Bash", "input": {"command": "ls"}}
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": tool_use_id,
                    "content": f"[40 items compressed to 4. Retrieve more: hash={hash_key}]",
                }
            ],
        },
        {"role": "assistant", "content": "Listed them."},
        {"role": "user", "content": query},
    ]


def test_messages_route_stops_reinjecting_an_old_compression(tmp_path) -> None:
    from tests.test_ccr_expansion_conversation_scope import _client

    cwd = str(tmp_path)
    with _client() as client:
        hash_key = _track_lead_compression(client.app.state.proxy, cwd)
        query = "review the auth middleware session handling"

        first = _forwarded_blob(_forwarded_request(client, cwd, _history(hash_key, query)))
        assert _EXPANSION_TAG in first

        # The same conversation keeps going: every request carries the marker.
        for i in range(12):
            _forwarded_request(client, cwd, _history(hash_key, f"unrelated step {i}"))

        late = _forwarded_blob(_forwarded_request(client, cwd, _history(hash_key, query)))

    assert _EXPANSION_TAG not in late


def test_same_output_in_a_new_occurrence_starts_a_fresh_age() -> None:
    tracker = ContextTracker()

    for turn in range(1, 13):
        _track_at(tracker, turn, ["tool:a"])
    assert _analyze(tracker, 12) == []  # occurrence a has aged out

    # Identical output, so the same hash, compressed again for a new tool call.
    _track_at(tracker, 13, ["tool:a", "tool:b"])
    assert _analyze(tracker, 13) == ["h1"]


def test_same_output_in_another_workspace_is_not_aged_by_the_first() -> None:
    tracker = ContextTracker()
    for turn in range(1, 13):
        _track_at(tracker, turn, ["tool:a"])

    _track_at(tracker, 13, ["tool:a"], workspace="ws-2")

    recs = tracker.analyze_query(_QUERY, 13, workspace_key="ws-2")
    assert [rec.hash_key for rec in recs] == ["h1"]


# A real 24-hex-char CCR hash: occurrence tracking only counts real markers.
_H = "a1b2c3d4e5f6a1b2c3d4e5f6"


def test_marker_occurrences_use_the_tool_use_id() -> None:
    from headroom.ccr.context_tracker import marker_occurrences

    found = marker_occurrences(_history(_H, "q", tool_use_id="toolu_9"), [_H])

    assert found == {_H: ["tool:toolu_9"]}


def test_messages_route_expands_the_same_output_in_a_new_conversation(tmp_path) -> None:
    from tests.test_ccr_expansion_conversation_scope import _client

    cwd = str(tmp_path)
    query = "review the auth middleware session handling"
    with _client() as client:
        hash_key = _track_lead_compression(client.app.state.proxy, cwd)
        for i in range(13):  # the first conversation ages its marker out
            _forwarded_request(client, cwd, _history(hash_key, f"unrelated step {i}"))
        assert _EXPANSION_TAG not in _forwarded_blob(
            _forwarded_request(client, cwd, _history(hash_key, query))
        )

        # Another conversation gets the identical output: same hash, new tool call.
        fresh = _forwarded_blob(
            _forwarded_request(client, cwd, _history(hash_key, query, tool_use_id="t2"))
        )

    assert _EXPANSION_TAG in fresh


def test_trimmed_history_does_not_revive_an_expired_text_marker() -> None:
    """A text marker has no tool_use_id; trimming moves its index (review on #5187)."""
    from headroom.ccr.context_tracker import marker_occurrences
    from headroom.proxy.helpers import apply_keep_last_turns

    marker = f"[40 items compressed to 4. Retrieve more: hash={_H}]"
    history = [
        {"role": "user", "content": "first task"},
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "list the auth middleware files"},
        {"role": "assistant", "content": f"Here they are: {marker}"},
        {"role": "user", "content": _QUERY},
    ]
    tracker = ContextTracker()
    assert marker_occurrences(history, [_H])[_H]
    for turn in range(1, 13):  # the marker at index 3 ages out
        tracker.track_compression(
            hash_key=_H,
            turn_number=turn,
            tool_name=None,
            original_count=40,
            compressed_count=4,
            workspace_key="ws",
            query_context="list auth middleware files",
            sample_content=_SAMPLE,
            occurrence_keys=marker_occurrences(history, [_H])[_H],
        )
    assert _analyze(tracker, 12) == []

    trimmed, dropped = apply_keep_last_turns(history, 1)
    assert dropped and f"hash={_H}" in str(trimmed[1]["content"]), "marker moved to index 1"
    tracker.track_compression(
        hash_key=_H,
        turn_number=13,
        tool_name=None,
        original_count=40,
        compressed_count=4,
        workspace_key="ws",
        query_context="list auth middleware files",
        sample_content=_SAMPLE,
        occurrence_keys=marker_occurrences(trimmed, [_H])[_H],
    )

    assert _analyze(tracker, 13) == []


def test_identical_text_output_in_a_new_conversation_starts_fresh() -> None:
    """Same compressed text, new conversation: a new occurrence (review on #5187)."""
    from headroom.ccr.context_tracker import marker_occurrences

    marker = f"[40 items compressed to 4. Retrieve more: hash={_H}]"
    first = [
        {"role": "user", "content": "list the auth middleware files"},
        {"role": "assistant", "content": f"Here they are: {marker}"},
        {"role": "user", "content": _QUERY},
    ]
    second = [
        {"role": "user", "content": "show me where sessions are validated"},
        {"role": "assistant", "content": f"Here they are: {marker}"},
        {"role": "user", "content": _QUERY},
    ]
    tracker = ContextTracker()

    def track(turn: int, history: list[dict]) -> None:
        tracker.track_compression(
            hash_key=_H,
            turn_number=turn,
            tool_name=None,
            original_count=40,
            compressed_count=4,
            workspace_key="ws",
            query_context="list auth middleware files",
            sample_content=_SAMPLE,
            occurrence_keys=marker_occurrences(history, [_H])[_H],
        )

    for turn in range(1, 13):
        track(turn, first)
    assert _analyze(tracker, 12) == []

    track(13, second)

    assert _analyze(tracker, 13) == [_H]


def test_turn_anchor_ignores_moving_cache_breakpoints() -> None:
    from headroom.ccr.context_tracker import marker_occurrences

    marker = f"Retrieve more: hash={_H}"
    plain = [{"role": "user", "content": [{"type": "text", "text": f"look {marker}"}]}]
    cached = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"look {marker}", "cache_control": {"type": "ephemeral"}}
            ],
        }
    ]
    assert marker_occurrences(plain, [_H]) == marker_occurrences(cached, [_H])


def test_bare_hash_mention_does_not_revive_an_expired_marker() -> None:
    """Only a recognised marker is an occurrence (review on #5187)."""
    from headroom.ccr.context_tracker import marker_occurrences

    history = [
        {"role": "user", "content": "list the auth middleware files"},
        {
            "role": "assistant",
            "content": f"Here: [40 items compressed to 4. Retrieve more: hash={_H}]",
        },
        {"role": "user", "content": _QUERY},
    ]
    tracker = ContextTracker()

    def track(turn: int, messages: list[dict]) -> None:
        tracker.track_compression(
            hash_key=_H,
            turn_number=turn,
            tool_name=None,
            original_count=40,
            compressed_count=4,
            workspace_key="ws",
            query_context="list auth middleware files",
            sample_content=_SAMPLE,
            occurrence_keys=marker_occurrences(messages, [_H])[_H],
        )

    for turn in range(1, 13):
        track(turn, history)
    assert _analyze(tracker, 12) == []

    follow_up = [
        *history,
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": f"Review the auth middleware for hash={_H} again"},
    ]
    assert marker_occurrences(follow_up, [_H]) == marker_occurrences(history, [_H])
    track(13, follow_up)

    assert _analyze(tracker, 13) == []


@pytest.mark.parametrize(
    "marker",
    [
        f"[40 items compressed to 4. Retrieve more: hash={_H}]",
        f"[120 lines compressed. hash={_H}]",
        f"[Log output compressed for brevity hash={_H}]",
        f"<<ccr:{_H[:12]} 30_rows_offloaded>>",
        f"[Read content stale: file changed. Retrieve original: hash={_H}]",
        f"[128 tokens compressed. Retrieve more: hash={_H}. Expires in 30m.]",
    ],
)
def test_supported_marker_formats_are_occurrences(marker: str) -> None:
    from headroom.ccr.context_tracker import marker_occurrences
    from headroom.ccr.tool_injection import CCRToolInjector

    hash_key = CCRToolInjector().marker_hashes(marker)[0]
    messages = [{"role": "user", "content": f"start {marker}"}]

    assert marker_occurrences(messages, [hash_key])[hash_key]
    assert marker_occurrences(
        [{"role": "user", "content": f"just mentioning hash={hash_key}"}], [hash_key]
    ) == {hash_key: []}


def _tool_message(blocks: list[str], tool_use_id: str = "toolu_1") -> dict:
    return {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": tool_use_id,
                "content": [{"type": "text", "text": b} for b in blocks],
            }
        ],
    }


def test_marker_in_any_nested_text_block_is_the_tool_calls_occurrence() -> None:
    from headroom.ccr.context_tracker import marker_occurrences

    message = _tool_message(
        ["first part of the output", f"[40 items compressed to 4. Retrieve more: hash={_H}]"],
        tool_use_id="toolu_7",
    )
    assert marker_occurrences([message], [_H]) == {_H: ["tool:toolu_7"]}


def test_marker_split_across_nested_blocks_is_not_a_marker() -> None:
    """Block boundaries are kept, as scan_for_markers keeps them."""
    from headroom.ccr.context_tracker import marker_occurrences
    from headroom.ccr.tool_injection import CCRToolInjector

    message = _tool_message(["[40 items compressed to 4.", f"Retrieve more: hash={_H}]"])
    detected = CCRToolInjector().scan_for_markers([message])
    found = marker_occurrences([message], [_H])[_H]
    # The second block alone still carries the "Retrieve more: hash=" form.
    assert bool(found) == (_H in detected)


@pytest.mark.parametrize("shape", ["one-block", "many-blocks"])
def test_marker_parsing_stays_linear_on_unclosed_parentheses(shape: str) -> None:
    """`[1 items compressed to 2 (` repeated: quadratic before (review on #5187)."""
    import time

    from headroom.ccr.context_tracker import marker_occurrences
    from headroom.ccr.tool_injection import CCRToolInjector

    unit, reps = "[1 items compressed to 2 (", 16_000  # about 416 KB
    blocks = [unit * reps] if shape == "one-block" else [unit] * reps
    messages = [_tool_message(blocks)]

    started = time.perf_counter()
    CCRToolInjector().scan_for_markers(messages)
    marker_occurrences(messages, [_H])
    elapsed = time.perf_counter() - started

    # About 0.04 s when linear; the quadratic scan took about 2 s per call.
    assert elapsed < 0.75, f"{elapsed:.2f}s"


def test_kompress_marker_with_its_source_line_note_is_recognised() -> None:
    from headroom.ccr.tool_injection import CCRToolInjector

    marker = (
        f"[120 words compressed to 40 (from 12 source lines). Original content preserved."
        f" Retrieve more: hash={_H}]"
    )
    assert CCRToolInjector().marker_hashes(marker) == [_H]
