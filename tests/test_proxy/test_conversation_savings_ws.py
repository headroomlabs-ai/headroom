"""Responses WebSocket savings, through ``handle_openai_responses_ws``.

One socket carries many ``response.create`` frames, and a client may send the
next before the previous response ends. Each response's record books its own
frame: its removals, its rows, and the conversation's running total as of the
newest frame whose response has ended, so the funnel splits new from replayed
removal (``conversation_savings``) exactly as it does for an HTTP request.
"""

from __future__ import annotations

import asyncio
import copy
import itertools
import json
import sys
from typing import Any

import pytest

from headroom.proxy.conversation_savings import (
    get_conversation_savings,
    reset_conversation_savings,
)


@pytest.fixture(autouse=True)
def _clean_ledger() -> Any:
    reset_conversation_savings()
    yield
    reset_conversation_savings()


@pytest.fixture
def _ten_and_one_per_million(monkeypatch: pytest.MonkeyPatch) -> Any:
    """``warm-model`` at $10/M uncached input and $1/M cache reads."""
    from types import SimpleNamespace

    from headroom.pricing.counterfactual import resolve_rates

    resolve_rates.cache_clear()
    monkeypatch.setattr(
        "headroom.pricing.counterfactual._litellm",
        lambda: SimpleNamespace(
            model_cost={
                "warm-model": {
                    "input_cost_per_token": 10e-6,
                    "cache_read_input_token_cost": 1e-6,
                    "litellm_provider": "openai",
                }
            }
        ),
    )
    monkeypatch.setattr(
        "headroom.pricing.litellm_pricing.resolve_litellm_model", lambda model: model
    )
    yield
    resolve_rates.cache_clear()


def _use_real_sinks(handler: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> Any:
    """Give ``handler`` the production metrics, savings tracker, ledger and
    cost tracker, writing under ``tmp_path``. Returns the ledger path."""
    from headroom.proxy.cost import CostTracker
    from headroom.proxy.prometheus_metrics import PrometheusMetrics
    from headroom.proxy.savings_tracker import SavingsTracker

    ledger = tmp_path / "savings_events.jsonl"
    monkeypatch.setenv("HEADROOM_SAVINGS_EVENTS_PATH", str(ledger))
    handler.cost_tracker = CostTracker()
    handler.metrics = PrometheusMetrics(
        savings_tracker=SavingsTracker(path=str(tmp_path / "proxy_savings.json")),
        cost_tracker=handler.cost_tracker,
    )
    return ledger


def _rows(ledger: Any) -> list[dict[str, Any]]:
    return [json.loads(line) for line in ledger.read_text().splitlines()]


def _row(event: dict[str, Any]) -> tuple[int, int, float]:
    """(saved, saved_replayed, cost_effective_usd) of one ledger event."""
    return (
        event.get("saved", 0),
        event.get("saved_replayed", 0),
        round(event.get("cost_effective_usd", 0), 6),
    )


# A cold turn's 1,024 removed tokens at $10/M, and a warm replay's: 2,048 of
# its 3,072 input tokens were cache reads, so two thirds of the replayed share
# is priced at $1/M and the rest at $10/M (``Region.HISTORY``).
_COLD_USD = 0.01024
_WARM_REPLAY_USD = round(1_024 * (2 / 3) * 1e-6 + 1_024 * (1 / 3) * 10e-6, 6)

_BIG, _SMALL = "log line " * 1_500, "3,000 log lines, compressed"


def _message(role: str, text: str) -> dict[str, Any]:
    kind = "output_text" if role == "assistant" else "input_text"
    return {"type": "message", "role": role, "content": [{"type": kind, "text": text}]}


def _create(items: list[dict[str, Any]], **fields: Any) -> str:
    response = {"model": "warm-model", **fields, "input": items}
    return json.dumps({"type": "response.create", "response": response})


def _completed(n: int, cached: int, uncached: int) -> str:
    usage = {
        "input_tokens": cached + uncached,
        "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": 0},
        "output_tokens": 50,
    }
    response = {"id": f"resp_{n}", "model": "warm-model", "usage": usage}
    return json.dumps({"type": "response.completed", "response": response})


def _created(n: int) -> str:
    return json.dumps({"type": "response.created", "response": {"id": f"resp_{n}"}})


def _ended(n: int, kind: str) -> str:
    return json.dumps({"type": f"response.{kind}", "response": {"id": f"resp_{n}"}})


_REJECTED = json.dumps(
    {"type": "error", "error": {"type": "invalid_request_error", "message": "rejected"}}
)


def _compress(payload: dict[str, Any], **_kwargs: Any) -> tuple[Any, ...]:
    """Stands in for ``_compress_openai_responses_payload``: every ``_BIG``
    text becomes ``_SMALL``, 1,024 tokens each."""
    out = copy.deepcopy(payload)
    parts = [
        part
        for item in out["input"]
        for part in item.get("content") or []
        if part.get("text") == _BIG
    ]
    for part in parts:
        part["text"] = _SMALL
    if not parts:
        return payload, False, 0, [], None, 0, 0, 0
    return out, True, 1_024 * len(parts), ["router:test"], "compressed", 1_000, 100, 4_096


def _router(count: Any) -> Any:
    """Stands in for the router step only, so the rest of the real Responses
    compression (tool search, turn hooks) runs: ``_BIG`` becomes ``_SMALL``,
    and the saving is what ``count`` makes of the input items' change."""
    from headroom.proxy.savings import _dump

    def route(payload: dict[str, Any], **_kwargs: Any) -> tuple[Any, ...]:
        out, modified, *_ = _compress(payload)
        saved = sum(count(_dump(i)) for i in payload["input"]) - sum(
            count(_dump(i)) for i in out["input"]
        )
        return out, modified, saved, ["router:test"], {}, [], 4_096 if modified else 0

    return route


async def _run_ws_session(
    handler: Any,
    frames: list[str],
    events: list[str | list[str]],
    *,
    pipelined: frozenset[int] = frozenset(),
    headers: dict[str, str] | None = None,
    fallback_usage: tuple[int, int, int, int, int, bool] | None = None,
    router_only: bool = False,
    scope: dict[str, Any] | None = None,
) -> list[Any]:
    """Run one session through ``handle_openai_responses_ws``. Like Codex,
    each frame waits for the previous frame's events, except a frame whose
    index is in ``pipelined``, sent right after the one before it. The
    upstream answers frame n with ``events[n]`` (one event or a list), once
    it has received n frames. With ``fallback_usage`` the upgrade is refused
    and the HTTP fallback returns that usage. Returns the bodies sent."""
    from tests.test_openai_codex_ws_lifecycle import (
        _DummyOpenAIHandler,
        _FakeUpstream,
        _FakeWebSocket,
        _FakeWebSocketDisconnect,
        _make_fake_websockets_module,
    )

    assert isinstance(handler, _DummyOpenAIHandler)

    groups = [[e] if isinstance(e, str) else e for e in events]
    # Events the client has seen before it sends frame i (the last entry:
    # before it hangs up). A pipelined frame goes out with the one before it.
    waits = [sum(len(g) for g in groups[:i]) for i in range(len(groups) + 1)]
    for i in sorted(pipelined):
        waits[i] = waits[i - 1]
    # The upstream answers frame i once the client has sent every frame it
    # sends before seeing that answer, so pipelined frames are both in flight.
    needs = [sum(w <= waits[i] for w in waits[:-1]) for i in range(len(groups))]

    class _Client(_FakeWebSocket):
        received = 0

        async def receive_text(self) -> str:
            turn, self.received = self.received, self.received + 1
            while len(self.sent_text) < waits[min(turn, len(waits) - 1)]:
                await asyncio.sleep(0.001)
            if self._frames:
                return self._frames.pop(0)
            raise _FakeWebSocketDisconnect("client closed")

    class _Upstream(_FakeUpstream):
        async def _iter(self):  # noqa: ANN202
            for need, group in zip(needs, groups, strict=True):
                while len(self.sent) < need:
                    await asyncio.sleep(0.001)
                for event in group:
                    yield event
            await asyncio.Event().wait()

    handler.config.optimize = True
    if router_only:
        count = handler.openai_provider.get_token_counter("warm-model").count_text
        handler._compress_openai_responses_live_text_units_with_router = _router(count)
    else:
        handler._compress_openai_responses_payload = _compress
    fallback_sent: list[str] = []
    if fallback_usage is not None:

        async def _fallback(websocket: Any, body: Any, raw: str, *_args: Any) -> Any:
            fallback_sent.append(raw)
            return fallback_usage

        handler._ws_http_fallback = _fallback
    upstream = _Upstream([e for g in groups for e in g])
    websockets = _make_fake_websockets_module(
        None if fallback_usage else upstream,
        connect_error=RuntimeError("HTTP 500") if fallback_usage else None,
    )
    client = _Client(frames=frames, headers=headers) if headers else _Client(frames=frames)
    if scope is not None:
        client.scope = scope
    # Swap only the websockets entry: restoring the whole of sys.modules undoes
    # lazy imports made meanwhile and breaks later tests in the same process.
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "websockets", websockets)
        await asyncio.wait_for(handler.handle_openai_responses_ws(client), timeout=10.0)
    sent = fallback_sent or upstream.sent
    return [json.loads(raw).get("response") or json.loads(raw) for raw in sent]


def _handler(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> tuple[Any, Any]:
    from tests.test_openai_codex_ws_lifecycle import _DummyOpenAIHandler

    handler = _DummyOpenAIHandler()
    return handler, _use_real_sinks(handler, monkeypatch, tmp_path)


# ── Serial turns book what the HTTP path books ─────────────────────────


@pytest.mark.asyncio
async def test_a_warm_replay_over_websocket_is_priced_as_history(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, _ten_and_one_per_million: Any
) -> None:
    """Two turns, each removing 1,024 tokens; turn two re-sends turn one and
    reports 2,048 cached + 1,024 uncached tokens. Turn two's removal is the
    one turn one made: booked as tokens, priced as replayed history, and kept
    out of the new-input rate, as on HTTP."""
    from headroom.savings_ledger import aggregate_savings

    turn_one = [_message("user", _BIG)]
    turn_two = [*turn_one, _message("assistant", "Mostly timeouts."), _message("user", "Which?")]
    handler, ledger = _handler(monkeypatch, tmp_path)

    sent = await _run_ws_session(
        handler,
        [_create(turn_one), _create(turn_two)],
        [_completed(1, 0, 3_072), _completed(2, 2_048, 1_024)],
    )

    assert [body["input"][0]["content"][0]["text"] for body in sent] == [_SMALL, _SMALL]
    assert [_row(e) for e in _rows(ledger)] == [
        (1_024, 0, _COLD_USD),
        (1_024, 1_024, _WARM_REPLAY_USD),
    ]
    m = handler.metrics
    assert m.tokens_saved_total == 2_048
    assert (m.new_input_saved_tokens_total, m.new_input_tokens_total) == (1_024, 4_096)
    assert aggregate_savings(ledger).lifetime["new_input_savings_percent"] == 20.0


# ── Each response books its own frame ──────────────────────────────────

# Full transcripts for the ordering cases. Only A and D carry ``_BIG``, so a
# re-send of either removes 1,024 tokens.
_TRANSCRIPTS = {
    "A": [_message("user", _BIG)],
    "B": [_message("user", "Summarize the deploy log.")],
    "C": [_message("user", "List the failing routes.")],
    "D": [_message("user", "Group the errors by route."), _message("user", _BIG)],
}


@pytest.mark.asyncio
@pytest.mark.parametrize("named", [True, False], ids=["created", "no-created"])
async def test_a_pipelined_replay_books_its_own_removals(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    _ten_and_one_per_million: Any,
    named: bool,
) -> None:
    """A completes, then a cold C and a replay of A go out back to back,
    before C's response. C removes nothing; the replay removes 1,024 tokens
    A already removed. C's row books nothing and the replay's books its own
    1,024 as history. A connection-wide delta booked the replay's removal on
    C's cold row, priced as fresh input, and nothing on the replay's."""
    handler, ledger = _handler(monkeypatch, tmp_path)

    def done(n: int, cached: int, uncached: int) -> list[str]:
        return ([_created(n)] if named else []) + [_completed(n, cached, uncached)]

    await _run_ws_session(
        handler,
        [
            _create(_TRANSCRIPTS["A"]),
            _create(_TRANSCRIPTS["C"]),
            _create([*_TRANSCRIPTS["A"], _message("user", "Which?")]),
        ],
        [done(1, 0, 3_072), done(2, 0, 1_000), done(3, 2_048, 1_024)],
        pipelined=frozenset({2}),
    )

    assert [_row(e) for e in _rows(ledger)] == [
        (1_024, 0, _COLD_USD),
        (0, 0, 0.0),
        (1_024, 1_024, _WARM_REPLAY_USD),
    ]
    assert handler.metrics.tokens_saved_total == 2_048


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("steps", "probe", "rows"),
    [
        # A standalone error retires B; C completes; A is still the replay.
        pytest.param("A B:rejected C", "A", [1_024, 0], id="rejected-then-completed"),
        # A rejected re-send of A defers its 1,024 to C's record.
        pytest.param("A A:rejected C", "A", [1_024, 1_024], id="deferred-rejection"),
        pytest.param("A! B!:rejected C!", "A", [1_024, 0], id="rejected-then-completed-unnamed"),
        pytest.param("A B:rejected B:rejected C", "A", [1_024, 0], id="two-rejections"),
        # An error after response.created fails that response; C still completes.
        pytest.param("A B:mid-error C", "A", [1_024, 0], id="error-mid-response"),
        pytest.param(
            "A B:mid-error-failed C", "A", [1_024, 0], id="error-mid-response-then-failed"
        ),
        pytest.param("A B:rejected A:incremental", "A", [1_024, 0], id="rejected-then-incremental"),
        pytest.param("A C:no-usage", "A", [1_024], id="completed-without-usage"),
        # D is sent before C's response ends; each response books its own frame.
        pytest.param("A C D:pipelined", "D", [1_024, 0, 1_024], id="pipelined"),
        # B is rejected while D's response runs, then D completes.
        pytest.param(
            "A D:created B:rejected-while-D-runs", "D", [1_024, 1_024], id="rejected-mid-flight"
        ),
    ],
)
async def test_each_websocket_response_books_its_own_frame(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    _ten_and_one_per_million: Any,
    steps: str,
    probe: str,
    rows: list[int],
) -> None:
    """Orderings of full transcripts on one connection, then a probe that
    re-sends one transcript plus a new item: 1,024 removals, 2,048 cached +
    1,024 uncached. ``rows`` is what each record before the probe books. A
    step is ``<transcript>`` (completes; ``!`` without ``response.created``)
    or ``<transcript>:<how>``. Whatever the ordering, the session books every
    frame's removals once, and the probe's are what an earlier turn removed."""
    frames: list[str] = []
    events: list[str | list[str]] = []
    pipelined: set[int] = set()
    named = "!" not in steps  # the upstream sends response.created
    for n, step in enumerate(steps.split(), start=1):
        name, _, how = step.partition(":")
        items = _TRANSCRIPTS[name.rstrip("!")]
        done = ([_created(n)] if named else []) + [_completed(n, 0, 1_000)]
        if how == "incremental":
            frames.append(_create([_message("user", "Go on.")], previous_response_id="resp_1"))
        else:
            frames.append(_create(items))
        events.append(
            {
                "": done,
                "rejected": [_REJECTED],
                "mid-error": [_created(n), _REJECTED],
                "mid-error-failed": [_created(n), _REJECTED, _ended(n, "failed")],
                "incremental": done,
                "no-usage": [_created(n), _ended(n, "completed")],
                "pipelined": done,
                "created": [_created(n)],
                "rejected-while-D-runs": [_REJECTED, _completed(n - 1, 0, 1_000)],
            }[how]
        )
        if how in {"pipelined", "rejected-while-D-runs"}:
            pipelined.add(n - 1)
    frames.append(_create([*_TRANSCRIPTS[probe], _message("user", "Which?")]))
    n = len(frames)
    events.append(([_created(n)] if named else []) + [_completed(n, 2_048, 1_024)])
    handler, ledger = _handler(monkeypatch, tmp_path)

    await _run_ws_session(handler, frames, events, pipelined=frozenset(pipelined))

    booked = _rows(ledger)
    assert [e.get("saved", 0) for e in booked[:-1]] == rows
    assert _row(booked[-1]) == (1_024, 1_024, _WARM_REPLAY_USD)
    removed = 1_024 * sum(raw.count(_BIG) for raw in frames)
    assert sum(e.get("saved", 0) for e in booked) == removed
    assert handler.metrics.tokens_saved_total == removed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome_b",
    [
        {"type": "response.failed", "response": {"id": "resp_2", "status": "failed"}},
        {"type": "response.incomplete", "response": {"id": "resp_2", "status": "incomplete"}},
        {"type": "error", "error": {"type": "invalid_request_error", "code": "rejected"}},
    ],
    ids=["failed", "incomplete", "rejected"],
)
async def test_a_failed_frame_is_booked_once_with_the_next_completion(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    _ten_and_one_per_million: Any,
    outcome_b: dict[str, Any],
) -> None:
    """Transcript A completes. B fails without usage (or ends incomplete, or
    is rejected). A ``previous_response_id`` turn on A completes and books
    B's deferred 1,024 as new removal. Then B plus a new item removes the
    same 1,024 again, with 2,048 cached and 1,024 uncached: that removal was
    made before, so it is priced as history and counted as new input once."""
    transcript_a = [_message("user", "Why does the deploy fail?")]
    transcript_b = [_message("user", _BIG)]
    handler, ledger = _handler(monkeypatch, tmp_path)

    await _run_ws_session(
        handler,
        [
            _create(transcript_a),
            _create(transcript_b),
            _create([_message("user", "Go on.")], previous_response_id="resp_1"),
            _create([*transcript_b, _message("user", "Which?")]),
        ],
        [
            _completed(1, 0, 1_000),
            json.dumps(outcome_b),
            _completed(3, 1_000, 100),
            _completed(4, 2_048, 1_024),
        ],
    )

    assert [_row(e) for e in _rows(ledger)] == [
        (0, 0, 0.0),
        (1_024, 0, round(1_024 * 10e-6, 6)),
        (1_024, 1_024, _WARM_REPLAY_USD),
    ]
    m = handler.metrics
    assert (m.tokens_saved_total, m.new_input_saved_tokens_total) == (2_048, 1_024)


@pytest.mark.asyncio
async def test_two_standalone_errors_fail_two_responses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, _ten_and_one_per_million: Any
) -> None:
    """A, B and an incremental C are sent back to back and each is bound by
    ``response.created``. Two standalone errors fail A and B, then C
    completes with usage. C's record books all three frames' removals: the
    second error used to select A again, leaving B's 2,048 for the residual,
    which had no input left to pair them with and dropped them. A and B are
    one conversation and B's transcript contains A's, so together they removed
    2,048 (their conversation's total), not 3,072; C's own 3,072 are new."""
    handler, ledger = _handler(monkeypatch, tmp_path)
    frames = [
        _create([_message("user", _BIG)]),
        _create([_message("user", _BIG), _message("user", _BIG)]),
        _create([_message("user", _BIG)] * 3, previous_response_id="resp_0"),
    ]

    await _run_ws_session(
        handler,
        frames,
        [
            [_created(1)],
            [_created(2)],
            [_created(3), _REJECTED, _REJECTED, _completed(3, 0, 9_000)],
        ],
        pipelined=frozenset({1, 2}),
    )

    assert [_row(e) for e in _rows(ledger)] == [(5_120, 0, round(5_120 * 10e-6, 6))]
    assert handler.metrics.tokens_saved_total == 5_120


def _lane(event: str, stream_id: str) -> str:
    """``event`` as upstream sends it on a stream_id lane."""
    return json.dumps({**json.loads(event), "stream_id": stream_id})


@pytest.mark.asyncio
async def test_a_later_sent_lane_that_starts_first_books_its_own_frame(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, _ten_and_one_per_million: Any
) -> None:
    """A planner create (1,024 removed) and a research create on another
    stream_id lane (2,048 removed) go out back to back. Upstream runs the
    lanes concurrently and research emits response.created and
    response.completed before planner starts. Each lane's response.created
    binds that lane's own create: research's row books 2,048 and planner's
    1,024. Pairing by send order bound research's response to planner's frame
    and booked 1,024 on research's usage, then 2,048 on planner's."""
    planner = [_message("user", "Plan the rollout."), _message("user", _BIG)]
    research = [_message("user", "Research the incident."), _message("user", _BIG)] * 2
    handler, ledger = _handler(monkeypatch, tmp_path)

    await _run_ws_session(
        handler,
        [
            _create(planner, stream_id="planner"),
            _create(research, stream_id="research"),
        ],
        [
            [
                _lane(_created(2), "research"),
                _lane(_completed(2, 0, 3_000), "research"),
            ],
            [
                _lane(_created(1), "planner"),
                _lane(_completed(1, 0, 3_000), "planner"),
            ],
        ],
        pipelined=frozenset({1}),
    )

    assert [e.get("saved", 0) for e in _rows(ledger)] == [2_048, 1_024]
    assert handler.metrics.tokens_saved_total == 3_072


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "shape", ["created-and-completed", "completed-alone"], ids=lambda s: f"untagged-{s}"
)
async def test_a_gateway_that_drops_stream_id_still_books_the_frame(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, _ten_and_one_per_million: Any, shape: str
) -> None:
    """One compressed create on stream_id ``research`` (2,048 removed). The
    gateway answers without echoing stream_id, either response.created and
    response.completed or response.completed alone. The one outstanding frame
    is unambiguous, so the response books its 2,048; exact lane matching
    alone left them all in the residual."""
    research = [_message("user", "Research the incident."), _message("user", _BIG)] * 2
    handler, ledger = _handler(monkeypatch, tmp_path)
    events = [_completed(1, 0, 3_000)]
    if shape == "created-and-completed":
        events.insert(0, _created(1))

    await _run_ws_session(handler, [_create(research, stream_id="research")], [events])

    assert [e.get("saved", 0) for e in _rows(ledger)] == [2_048]
    assert handler.metrics.tokens_saved_total == 2_048


@pytest.mark.asyncio
async def test_an_untagged_error_fails_the_running_default_lane_response(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, _ten_and_one_per_million: Any
) -> None:
    """A default-lane response is running when a ``research`` create (2,048
    removed) goes out. The default response ends in an untagged standalone
    error, then research is created and completes. The error belongs to the
    default lane's running response, not to research's queued create, so
    research's row books its own 2,048. Retiring the only named lane's create
    booked 0 for research and left its removals in no record."""
    default = [_message("user", "Plan the rollout."), _message("user", _BIG)]
    research = [_message("user", "Research the incident."), _message("user", _BIG)] * 2
    handler, ledger = _handler(monkeypatch, tmp_path)

    await _run_ws_session(
        handler,
        [_create(default), _create(research, stream_id="research")],
        [
            [_created(1)],
            [
                _REJECTED,
                _lane(_created(2), "research"),
                _lane(_completed(2, 0, 3_000), "research"),
            ],
        ],
        pipelined=frozenset({1}),
    )

    assert [e.get("saved", 0) for e in _rows(ledger)] == [2_048]
    assert handler.metrics.tokens_saved_total == 2_048


@pytest.mark.parametrize(
    ("error_lane", "error_code"),
    [
        pytest.param("research", None, id="error-names-the-lane"),
        pytest.param(None, "invalid_stream_id", id="invalid_stream_id-names-no-lane"),
    ],
)
def test_a_standalone_error_rejects_the_create_on_its_lane(
    error_lane: str | None, error_code: str | None
) -> None:
    """Planner's create (100 removed, conversation a) goes out, then another
    lane's (200 removed, conversation b; its stream_id malformed in the second
    case). An error on that lane, or an ``invalid_stream_id`` error naming
    none, rejects the second create and not the older planner one. Planner's
    response then books its own 100: a keyed record books only its own
    conversation, so the rejected create's 200 waits. Send-order pairing
    retired planner's create and bound its response to the other: 200."""
    from headroom.proxy.handlers.openai import _WS_MALFORMED_LANE, _WsFrame, _WsTurnMeasures

    other = _WS_MALFORMED_LANE if error_code else "research"
    turns = _WsTurnMeasures()
    turns.sent(_WsFrame(saved=100, conversation=("a", 100)), "planner")
    turns.sent(_WsFrame(saved=200, conversation=("b", 200)), other)
    turns.errored(None, error_lane, error_code)
    turns.created("r1", "planner")
    turns.ended("r1", completed=True, lane="planner")
    booking = turns.take_completed()

    assert booking is not None
    assert (booking.saved, booking.conversation) == (100, ("a", 100))


# ── One conversation across sockets ────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("second_session", "replay", "replayed"),
    [
        pytest.param("sess-1", "socket", 1_024, id="reconnect"),
        pytest.param("sess-1", "fallback", 1_024, id="reconnect-then-fallback"),
        pytest.param("sess-1", "after-error", 1_024, id="error-then-reconnect"),
        pytest.param("sess-2", "socket", 0, id="another-session"),
    ],
)
async def test_a_reconnect_replays_the_session_header_s_conversation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    _ten_and_one_per_million: Any,
    second_session: str,
    replay: str,
    replayed: int,
) -> None:
    """Codex names its conversation with a ``session_id`` header and no body
    id. A turn removes 1,024 tokens on one socket; a second socket (or, when
    the upgrade is refused, the HTTP fallback) re-sends that transcript plus
    a new item, removing the same 1,024 with 2,048 cached + 1,024 uncached.
    The same header is the same conversation, so the removal is replayed
    history; another session's header is not."""
    transcript = [_message("user", _BIG)]
    re_sent = [*transcript, _message("assistant", "Mostly timeouts."), _message("user", "Which?")]
    handler, ledger = _handler(monkeypatch, tmp_path)

    def headers(session: str) -> dict[str, str]:
        return {
            "authorization": "Bearer test",
            "user-agent": "codex-cli/0.5",
            "session_id": session,
        }

    first_frames = [_create(transcript)]
    first_events: list[str | list[str]] = [_completed(1, 0, 3_072)]
    if replay == "after-error":
        first_frames.append(_create(re_sent))
        first_events.append(_REJECTED)
    await _run_ws_session(handler, first_frames, first_events, headers=headers("sess-1"))
    if replay == "fallback":
        await _run_ws_session(
            handler,
            [_create(re_sent)],
            [],
            headers=headers(second_session),
            fallback_usage=(3_072, 50, 2_048, 0, 1_024, False),
        )
    else:
        await _run_ws_session(
            handler,
            [_create(re_sent)],
            [_completed(2, 2_048, 1_024)],
            headers=headers(second_session),
        )

    last = [e for e in _rows(ledger) if e.get("saved")][-1]
    assert (last["saved"], last.get("saved_replayed", 0)) == (1_024, replayed)
    usd = _WARM_REPLAY_USD if replayed else round(1_024 * 10e-6, 6)
    assert round(last["cost_effective_usd"], 6) == usd


@pytest.mark.asyncio
async def test_an_http_fallback_replay_is_priced_as_history(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, _ten_and_one_per_million: Any
) -> None:
    """A transcript with an explicit conversation id completes over a
    socket. The next socket's upgrade is refused and the HTTP fallback
    serves the re-send: 1,024 removed, 2,048 cached + 1,024 uncached. The
    session's residual record carries the fallback frame's running total, so
    the removal is replayed history."""
    meta = {"metadata": {"conversation_id": "conv-7"}}
    transcript = [_message("user", _BIG)]
    re_sent = [*transcript, _message("assistant", "Mostly timeouts."), _message("user", "Which?")]
    handler, ledger = _handler(monkeypatch, tmp_path)

    await _run_ws_session(handler, [_create(transcript, **meta)], [_completed(1, 0, 3_072)])
    sent = await _run_ws_session(
        handler,
        [_create(re_sent, **meta)],
        [],
        fallback_usage=(3_072, 50, 2_048, 0, 1_024, False),
    )

    assert sent[0]["input"][0]["content"][0]["text"] == _SMALL
    assert [_row(e) for e in _rows(ledger) if e.get("saved")] == [
        (1_024, 0, _COLD_USD),
        (1_024, 1_024, _WARM_REPLAY_USD),
    ]


# ── Edits outside compression never move the replayed share ───────────

_TOOLS = [
    {
        "type": "function",
        "name": f"lookup_{i}",
        "description": (f"Look up record kind {i} in the inventory service. " * 6).strip(),
        "parameters": {
            "type": "object",
            "properties": {"id": {"type": "string", "description": "Record id."}},
        },
    }
    for i in range(14)
]


class _ShortenToolDescriptions:
    """A tools-only turn hook: it shrinks every tool description and leaves
    the messages alone, so its saving is booked as a tool saving."""

    name = "shorten_tool_descriptions"
    savings_source = "test_hook"
    stream_safe = True

    def on_request(self, ctx: Any) -> None:
        ctx.tools = [{**tool, "description": "Look up a record."} for tool in ctx.tools or []]


@pytest.mark.asyncio
@pytest.mark.parametrize("big", ["replayed", "new"])
@pytest.mark.parametrize("edit", ["tool_search", "tools_hook"])
async def test_tool_edits_never_move_the_replayed_share(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    _ten_and_one_per_million: Any,
    big: str,
    edit: str,
) -> None:
    """Two turns through the real Responses compression (only the router step
    is fixed: it shortens ``_BIG``), once plain and once with Tool Search
    adding metadata to the tools or a tools-only turn hook shrinking them.
    Neither edit is compression, so turn two's replayed share is the same in
    both arms: all of its removal when it sat in the re-sent item, none when
    it was in the new one."""
    from types import SimpleNamespace

    from headroom.proxy.turn_hooks import clear_turn_hooks, register_turn_hook

    first = [_message("user", _BIG if big == "replayed" else "Why does the deploy fail?")]
    second = [
        *first,
        _message("assistant", "Mostly timeouts."),
        _message("user", _BIG if big == "new" else "Which?"),
    ]
    # Not Codex: Tool Search is off for Codex, which cannot run the injected tool.
    headers = {"authorization": "Bearer test", "x-client": "test-client"}

    async def arm(edited: bool, path: Any) -> tuple[list[tuple[int, int]], int, list[Any]]:
        reset_conversation_savings()
        path.mkdir()
        handler, ledger = _handler(monkeypatch, path)
        # A deterministic length counter, so added tool metadata has a size.
        counter = SimpleNamespace(count_text=lambda text: len(text) // 4)
        handler.openai_provider.get_token_counter = lambda _model: counter
        clear_turn_hooks()
        monkeypatch.delenv("HEADROOM_OPENAI_TOOL_SEARCH_MODELS", raising=False)
        if edited and edit == "tool_search":
            monkeypatch.setenv("HEADROOM_OPENAI_TOOL_SEARCH_MODELS", "warm-model")
        if edited and edit == "tools_hook":
            register_turn_hook(_ShortenToolDescriptions())
        try:
            sent = await _run_ws_session(
                handler,
                [_create(first, tools=_TOOLS), _create(second, tools=_TOOLS)],
                [_completed(1, 0, 3_072), _completed(2, 2_048, 1_024)],
                headers=headers,
                router_only=True,
            )
        finally:
            clear_turn_hooks()
        # Compression's share of each row: the edit's own saving, if any, is
        # booked beside it as a tool saving.
        events = _rows(ledger)
        compression = [
            (e["saved"] - e.get("saved_tool_schema", 0), e.get("saved_replayed", 0)) for e in events
        ]
        return compression, handler.metrics.new_input_saved_tokens_total, sent

    plain = await arm(False, tmp_path / "plain")
    edited = await arm(True, tmp_path / "edited")

    assert edited[2][1]["tools"] != plain[2][1]["tools"]  # the edit reached the wire
    removed = plain[0][1][0]
    assert removed > 0 and plain[0][1] == (removed, removed if big == "replayed" else 0)
    assert edited[:2] == plain[:2]


# ── The pairing on its own ─────────────────────────────────────────────


@pytest.mark.parametrize(
    ("ops", "booked", "unbooked"),
    [
        # Headroom's memory continuation (no savings) is rejected.
        pytest.param(
            "sent:100 created:r1 ended:r1 sent:0 errored sent:50 created:r2 ended:r2",
            "100 50",
            0,
            id="continuation-rejected",
        ),
        # A client frame is rejected after a continuation completed.
        pytest.param(
            "sent:100 created:r1 ended:r1 sent:0 created:r2 ended:r2 sent:50 errored",
            "100 0",
            50,
            id="rejected-after-continuation",
        ),
        # Disconnect with one frame bound to a response and one not.
        pytest.param("sent:100 created:r1 sent:50", "", 150, id="disconnect-bound-and-unbound"),
        # A completion nothing booked is left for the residual.
        pytest.param("sent:100 created:r1 ended:r1/held", "", 100, id="unbooked-completion"),
        # An error naming its response fails that frame, not the newer one.
        pytest.param(
            "sent:100 created:r1 sent:50 errored:r1 ended:r1/failed created:r2 ended:r2",
            "none 150",
            0,
            id="error-naming-its-response",
        ),
        # Once responses are named, an unknown id ends nothing.
        pytest.param(
            "sent:100 created:r1 ended:r9 ended:r1", "none 100", 0, id="unknown-id-once-named"
        ),
        # Fallback, no response.created: responses end frames in send order.
        pytest.param(
            "sent:100 sent:50 ended:x ended:y/failed", "100 none", 50, id="fallback-send-order"
        ),
        # A completion without usage defers its frame to the next completion.
        pytest.param(
            "sent:100 created:r1 ended:r1/no-usage sent:50 created:r2 ended:r2",
            "none 150",
            0,
            id="completed-without-usage",
        ),
        # C and the replay D are in flight together.
        pytest.param(
            "sent:100 created:r1 ended:r1 sent:0 sent:80 created:r2 created:r3 ended:r2 ended:r3",
            "100 0 80",
            0,
            id="pipelined",
        ),
        # The review's order: three bound responses, two standalone errors,
        # then C completes. The second error fails B, not A again.
        pytest.param(
            "sent:100 sent:200 sent:300 created:r1 created:r2 created:r3 errored errored ended:r3",
            "600",
            0,
            id="two-errors-all-bound",
        ),
        # The same, then the failed responses' own terminal events arrive.
        pytest.param(
            "sent:100 sent:200 sent:300 created:r1 created:r2 created:r3 errored errored"
            " ended:r1/failed ended:r2/failed ended:r3",
            "none none 600",
            0,
            id="two-errors-then-their-terminal-events",
        ),
        # A third error finds no response left to fail.
        pytest.param(
            "sent:100 sent:200 created:r1 created:r2 errored errored errored"
            " sent:300 created:r3 ended:r3",
            "600",
            0,
            id="more-errors-than-responses",
        ),
    ],
)
def test_websocket_responses_pair_with_their_own_frames(
    ops: str, booked: str, unbooked: int
) -> None:
    """``_WsTurnMeasures`` on its own, then a disconnect: what each
    completion's record books (``none`` for a response that did not complete
    with usage) and what is left for the session's residual record. Every
    frame's savings are booked exactly once."""
    from headroom.proxy.handlers.openai import _WsFrame, _WsTurnMeasures

    taken: list[str] = []
    sent = 0
    turns = _WsTurnMeasures()
    for op in ops.split():
        verb, _, arg = op.partition(":")
        arg, _, how = arg.partition("/")
        if verb == "sent":
            sent += int(arg)
            turns.sent(_WsFrame(saved=int(arg)))
        elif verb == "created":
            turns.created(arg)
        elif verb == "ended":
            turns.ended(arg, completed=how in {"", "held"})
            if how != "held":
                booking = turns.take_completed()
                taken.append("none" if booking is None else str(booking.saved))
        else:
            turns.errored(arg or None)
    left = turns.close()
    assert (" ".join(taken), left.saved) == (booked, unbooked)
    assert sum(int(t) for t in taken if t != "none") + left.saved == sent


def test_a_record_never_carries_a_running_total_still_in_flight() -> None:
    """A keyed record carries the running total of its conversation's
    newest-sent frame whose response has ended, never that of a frame still
    awaiting its response. A frame nothing rewrote carries none."""
    from headroom.proxy.handlers.openai import _WsFrame, _WsTurnMeasures

    turns = _WsTurnMeasures()

    def complete(response_id: str) -> tuple[str | None, int] | None:
        turns.ended(response_id, completed=True)
        booking = turns.take_completed()
        assert booking is not None
        return booking.conversation

    turns.sent(_WsFrame(saved=100, conversation=("conv", 100)))
    turns.created("r1")
    assert complete("r1") == ("conv", 100)
    # C (not rewritten) and the replay D (rewritten) go out back to back.
    turns.sent(_WsFrame())
    turns.sent(_WsFrame(saved=180, conversation=("conv", 180)))
    turns.created("r2")
    turns.created("r3")
    assert complete("r2") is None  # nothing rewritten, and not D's: D is in flight
    assert complete("r3") == ("conv", 180)
    # E is rewritten and rejected; F (not rewritten) completes and books
    # E's deferred savings as a part priced with E's own running total.
    turns.sent(_WsFrame(saved=250, conversation=("conv", 250)))
    turns.errored(None)
    turns.sent(_WsFrame())
    turns.created("r4")
    turns.ended("r4", completed=True)
    booking = turns.take_completed()
    assert booking is not None and (booking.saved, booking.conversation) == (250, None)
    assert booking.parts == [("conv", 250, 250, 0, 250)]


# ── Reverse completion and zero-input residuals (review of 12-03, 12-12) ──


@pytest.mark.asyncio
async def test_a_reverse_named_completion_books_its_own_conversation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, _ten_and_one_per_million: Any
) -> None:
    """A (thread tA, 2,048 removed) and B (thread tB, 1,024) go out back to
    back and both are bound by ``response.created``; B completes first. Each
    record books its own frame under its own conversation: B 1,024 fresh,
    then A 2,048 fresh. A record that took the newest frame's key booked A's
    as 1,024 replayed under B's total."""
    handler, ledger = _handler(monkeypatch, tmp_path)
    a = _create([_message("user", _BIG), _message("user", _BIG)], thread_id="tA")
    b = _create([_message("user", _BIG)], thread_id="tB")

    await _run_ws_session(
        handler,
        [a, b],
        [[_created(1)], [_created(2), _completed(2, 0, 1_000), _completed(1, 0, 2_000)]],
        pipelined=frozenset({1}),
    )

    assert [_row(e) for e in _rows(ledger)] == [
        (1_024, 0, _COLD_USD),
        (2_048, 0, round(2_048 * 10e-6, 6)),
    ]
    assert handler.metrics.tokens_saved_total == 3_072


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rejected_bigs", [1, 5], ids=["smaller-rejected-total", "larger-rejected-total"]
)
async def test_a_rejected_frame_without_usage_leaves_the_baseline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    _ten_and_one_per_million: Any,
    rejected_bigs: int,
) -> None:
    """A turn removes 4,096 tokens under a session header. A second socket
    under that header sends a frame removing 1,024 (or 5,120) and is
    rejected with no usage. The original transcript is then replayed over
    the HTTP fallback, with usage: all of its 4,096 removals are replayed
    history. The usage-less residual of the rejected socket used to replace
    the baseline (fresh 3,072 after the smaller one) and, after the larger,
    book a phantom 1,024 of novel tokens with no provider input."""
    headers = {"authorization": "Bearer test", "user-agent": "codex-cli/0.5", "session_id": "s-1"}
    baseline = [_message("user", _BIG)] * 4
    handler, ledger = _handler(monkeypatch, tmp_path)

    await _run_ws_session(handler, [_create(baseline)], [_completed(1, 0, 6_000)], headers=headers)
    await _run_ws_session(
        handler,
        [_create([_message("user", _BIG)] * rejected_bigs + [_message("user", "other")])],
        [_REJECTED],
        headers=headers,
    )
    await _run_ws_session(
        handler,
        [_create([*baseline, _message("user", "Which?")])],
        [],
        headers=headers,
        fallback_usage=(6_000, 50, 4_000, 0, 2_000, False),
    )

    booked = [_row(e)[:2] for e in _rows(ledger) if e.get("saved")]
    assert booked == [(4_096, 0), (4_096, 4_096)]
    assert handler.metrics.tokens_saved_total == 8_192


def test_failed_frames_stay_bounded_and_late_terminal_events_still_match() -> None:
    """A response that gets ``response.created`` then a standalone ``error``
    and no terminal event, alternating with a successful named response,
    used to leave every failed frame listed. Past the bound the oldest are
    forgotten (their savings are already deferred and booked); a recent one
    still matches its late terminal event."""
    from headroom.proxy.handlers.openai import _WsFrame, _WsTurnMeasures

    turns = _WsTurnMeasures()
    booked = 0
    for n in range(200):
        turns.sent(_WsFrame(saved=10))
        turns.created(f"f{n}")
        turns.errored(None)
        turns.sent(_WsFrame(saved=5))
        turns.created(f"ok{n}")
        turns.ended(f"ok{n}", completed=True)
        booking = turns.take_completed()
        assert booking is not None
        booked += booking.saved
    assert len(turns._frames) <= turns._MAX_FAILED_FRAMES
    assert booked + turns.close().saved == 200 * 15

    turns.sent(_WsFrame(saved=7))
    turns.created("late")
    turns.errored("late")
    turns.sent(_WsFrame(saved=3))
    turns.created("next")
    turns.ended("late", completed=False)  # its own terminal event, long after
    assert [f.response_id for f in turns._frames] == ["next"]


_A, _B = 200, 50


# Which conversations the two frames belong to. ``a-incremental`` and
# ``b-incremental``: that frame has a ``previous_response_id``, so compression
# rewrote it but it names no conversation key (``(None, total)``).
_MIXES = ["same", "same-shorter", "other", "a-incremental", "b-incremental"]
_ENDS = ["completed", "failed", "rejected", "no-usage", "error-late"]
# Without response.created responses end in send order, and a rejected frame's
# error arrives before a later frame is bound, so neither is reversed.
# ``error-late``: an error names the bound response, whose own terminal event
# (response.failed) arrives after everything else.
_PAIRINGS = [
    pytest.param(
        a,
        b,
        order,
        mix,
        named,
        id=f"{a}-{b}-{order}-{mix}-{'named' if named else 'unnamed'}",
    )
    for a, b, order, mix, named in itertools.product(
        _ENDS, _ENDS, ["forward", "reverse"], _MIXES, [True, False]
    )
    if (order == "forward" or (named and "rejected" not in (a, b)))
    and (named or "error-late" not in (a, b))
]


@pytest.mark.parametrize(("a_ends", "b_ends", "order", "mix", "named"), _PAIRINGS)
def test_every_pairing_of_two_frames_books_each_under_its_own_conversation(
    a_ends: str, b_ends: str, order: str, mix: str, named: bool
) -> None:
    """Two frames sent back to back: each ends (completed with usage, failed,
    rejected by a standalone ``error``, completed without usage, or failed by
    an error and then its late terminal event), named or not, in one
    conversation or two, one of them an incremental frame with no
    conversation key, in send order or reversed. Oracle: a completed frame's
    record books its own removals plus those of earlier-ended failed frames
    of that same conversation (an unkeyed record, every one's); every other
    removal waits for its conversation's next completion, and a keyed record
    never takes a pair of another key. A keyed record carries the pair of its
    conversation's newest-sent frame that has ended. Fed through
    ``ConversationSavings`` as the funnel does, each conversation's baseline
    is that frame's total, replaying it books 0 novel, and a record that
    removed nothing books none. Nothing is booked twice or lost."""
    from headroom.proxy.conversation_savings import ConversationSavings
    from headroom.proxy.handlers.openai import _WsFrame, _WsTurnMeasures

    frames = {
        "A": _WsFrame(saved=_A, conversation=(None if mix == "a-incremental" else "ca", _A)),
        "B": _WsFrame(
            saved=_B,
            conversation={
                "same": ("ca", _A + _B),
                "same-shorter": ("ca", _B),  # a newer, shorter transcript
                "other": ("cb", _B),
                "a-incremental": ("cb", _B),
                "b-incremental": (None, _B),
            }[mix],
        ),
    }
    ends = {"A": a_ends, "B": b_ends}
    pair = {name: f.conversation for name, f in frames.items()}
    saved = {name: f.saved for name, f in frames.items()}
    ledger = ConversationSavings()
    turns = _WsTurnMeasures(ledger)
    for name in "AB":
        turns.sent(frames[name])
    rid = {"A": "r1", "B": "r2"}
    records: dict[str, Any] = {}
    waiting: list[str] = []  # ended without a record, in the order they ended
    ended: list[str] = []
    expected: dict[str, tuple[int, tuple[str | None, int], int | None]] = {}
    baseline: dict[str, int] = {}  # key -> total of its newest-sent ended frame

    def take(name: str) -> None:
        records[name] = booking = turns.take_completed()
        assert booking is not None
        key = pair[name][0]
        # A keyed record books its conversation's waiting savings; an unkeyed
        # one has no total to cap them, so it books every one's.
        same = [w for w in waiting if key is None or pair[w][0] == key]
        if key is None:
            conversation, base = pair[name], None
        else:
            newest = max((f for f in ended if pair[f][0] == key), key=lambda f: "AB".index(f))
            # The cap covers the savings the record carries; the baseline is
            # the newest-sent ended frame's total, not the cap.
            conversation = (key, max(pair[f][1] for f in [name, *same]))
            # It also stays at the credit already booked: the deferred frames
            # this record books.
            booked = [pair[w][1] for w in same if pair[w][0] == key]
            base = max([pair[newest][1], *booked])
            baseline[key] = base
        expected[name] = (saved[name] + sum(saved[w] for w in same), conversation, base)
        waiting[:] = [w for w in waiting if w not in same]
        if booking.conversation is not None:
            ledger.novel(*booking.conversation, booking.baseline, floor=booking.floor)

    def end(name: str) -> None:
        ended.append(name)
        if ends[name] == "rejected":
            turns.errored(None)
            waiting.append(name)
        elif ends[name] == "error-late":
            turns.errored(rid[name])
            waiting.append(name)
        elif ends[name] == "completed":
            turns.ended(rid[name], completed=True)
            take(name)
        else:
            turns.ended(rid[name], completed=False)
            waiting.append(name)

    if named:
        for name in "AB":
            if ends[name] != "rejected":
                turns.created(rid[name])
            else:
                end(name)
        for name in "AB" if order == "forward" else "BA":
            if ends[name] != "rejected":
                end(name)
        for name in "AB":
            if ends[name] == "error-late":
                turns.ended(rid[name], completed=False)  # its own, late terminal event
    else:
        for name in "AB":
            end(name)
    # An uncompressed completion afterwards removes nothing: it must book none.
    turns.sent(_WsFrame())
    turns.created("probe")
    turns.ended("probe", completed=True)
    probe = turns.take_completed()
    assert probe is not None
    if probe.saved == 0 and probe.conversation is not None:
        assert ledger.novel(*probe.conversation) in (0, None)
    elif probe.conversation is not None:
        ledger.novel(*probe.conversation, probe.baseline)
        if (probe_key := probe.conversation[0]) is not None:  # it took waiting savings
            newest = max((f for f in ended if pair[f][0] == probe_key), key=lambda f: "AB".index(f))
            deferred = [pair[w][1] for w in waiting if pair[w][0] == probe_key]
            baseline[probe_key] = max([pair[newest][1], *deferred])
    for name, booking in records.items():
        assert (booking.saved, booking.conversation, booking.baseline) == expected[name], name
    for key, total in baseline.items():
        assert ledger._seen[key] == total, key
        assert ledger.novel(key, total) == 0, key
    left = turns.close()
    assert sum(r.saved for r in records.values()) + probe.saved + left.saved == _A + _B


@pytest.mark.asyncio
async def test_a_same_conversation_reverse_completion_keeps_the_newest_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, _ten_and_one_per_million: Any
) -> None:
    """A (1,024 removed) and B (2,048) of one conversation go out back to back
    and B completes first. A's record must not lower the baseline to A's own
    1,024: replaying B afterwards books its 2,048 as history. A record that
    carried its own pair booked 1,024 of the replay as fresh input."""
    handler, ledger = _handler(monkeypatch, tmp_path)
    a = _create([_message("user", _BIG)], thread_id="tX")
    b = _create([_message("user", _BIG), _message("user", _BIG)], thread_id="tX")
    replay = _create([_message("user", _BIG), _message("user", _BIG), _message("user", "Which?")])
    replay = replay.replace('"model"', '"thread_id": "tX", "model"')

    await _run_ws_session(
        handler,
        [a, b, replay],
        [
            [_created(1)],
            [_created(2), _completed(2, 0, 2_000), _completed(1, 0, 1_000)],
            [_created(3), _completed(3, 2_048, 1_024)],
        ],
        pipelined=frozenset({1}),
    )

    rows = [_row(e)[:2] for e in _rows(ledger)]
    assert rows[-1] == (2_048, 2_048)
    assert handler.metrics.tokens_saved_total == sum(r[0] for r in rows)


@pytest.mark.asyncio
async def test_a_shorter_newer_reverse_completion_books_both_frames(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, _ten_and_one_per_million: Any
) -> None:
    """A (2,048 removed) and a shorter B (1,024) of one conversation go out
    back to back and B completes first. A's record books against its own
    2,048 (1,024 fresh, 1,024 replayed), not B's 1,024, and leaves the
    baseline at B's total: replaying B afterwards is entirely replayed.
    Both records used to book 1,024, 2,048 of the 3,072 removed."""
    handler, ledger = _handler(monkeypatch, tmp_path)
    a = _create([_message("user", _BIG), _message("user", _BIG)], thread_id="tX")
    b = _create([_message("user", _BIG)], thread_id="tX")
    replay = _create([_message("user", _BIG)], thread_id="tX")

    await _run_ws_session(
        handler,
        [a, b, replay],
        [
            [_created(1)],
            [_created(2), _completed(2, 0, 1_000), _completed(1, 0, 2_000)],
            [_created(3), _completed(3, 1_000, 100)],
        ],
        pipelined=frozenset({1}),
    )

    rows = [_row(e)[:2] for e in _rows(ledger)]
    assert rows == [(1_024, 0), (2_048, 1_024), (1_024, 1_024)]
    assert handler.metrics.tokens_saved_total == sum(r[0] for r in rows)


@pytest.mark.asyncio
async def test_a_late_failure_after_an_error_books_nothing_for_the_next_turn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, _ten_and_one_per_million: Any
) -> None:
    """A (2,048 removed) gets ``response.created`` and a standalone ``error``.
    A shorter B (1,024) of the conversation completes. A's own late
    ``response.failed`` then arrives, and an uncompressed C completes. C
    removed nothing, so its row books nothing: the late event used to
    recreate A's savings bucket empty and C adopted its pair, booking 1,024
    novel tokens with 0 removed."""
    handler, ledger = _handler(monkeypatch, tmp_path)
    a = _create([_message("user", _BIG), _message("user", _BIG)], thread_id="tX")
    b = _create([_message("user", _BIG)], thread_id="tX")
    c = _create([_message("user", "Thanks.")], thread_id="tX")

    await _run_ws_session(
        handler,
        [a, b, c],
        [
            [_created(1), _REJECTED],
            [_created(2), _completed(2, 0, 1_000), _ended(1, "failed")],
            [_created(3), _completed(3, 1_000, 100)],
        ],
    )

    rows = _rows(ledger)
    assert rows[-1].get("saved", 0) == 0
    assert handler.metrics.tokens_saved_total == sum(e.get("saved", 0) for e in rows)
    assert handler.metrics.new_input_saved_tokens_total == handler.metrics.tokens_saved_total


def test_deferred_overflow_stays_available_to_a_record_that_can_book_it() -> None:
    """17 conversations each defer 100 tokens (the bound is 16). An unrelated
    keyed frame saving 50 completes, then an incremental frame with usage
    that removed nothing. A keyed record is capped at its running total, so it
    must not take the oldest conversation's overflow (it lost 100 of it); the
    record with no key books every conversation's, all 1,700."""
    from headroom.proxy.handlers.openai import _WsFrame, _WsTurnMeasures

    turns = _WsTurnMeasures()
    for n in range(17):
        turns.sent(_WsFrame(saved=100, conversation=(f"c{n}", 100)))
        turns.errored(None)
    turns.sent(_WsFrame(saved=50, conversation=("other", 50)))
    turns.created("r1")
    turns.ended("r1", completed=True)
    keyed = turns.take_completed()
    assert keyed is not None and keyed.saved == 50
    turns.sent(_WsFrame(conversation=(None, 0)))  # previous_response_id, nothing removed
    turns.created("r2")
    turns.ended("r2", completed=True)
    incremental = turns.take_completed()
    assert incremental is not None and incremental.saved == 1_700
    assert incremental.conversation is not None and incremental.conversation[0] is None
    assert turns.close().saved == 0


def test_unkeyed_buckets_stay_outside_the_keyed_capacity() -> None:
    """Savings no conversation owns (frames compression did not rewrite, and
    rewritten frames with no key) do not count against the 16 conversations a
    socket keeps deferred, so they never push a keyed bucket out."""
    from headroom.proxy.handlers.openai import _WsFrame, _WsTurnMeasures

    turns = _WsTurnMeasures()
    turns.sent(_WsFrame(saved=7))  # not rewritten
    turns.errored(None)
    turns.sent(_WsFrame(saved=9, conversation=(None, 9)))  # rewritten, no key
    turns.errored(None)
    for n in range(16):
        turns.sent(_WsFrame(saved=100, conversation=(f"c{n}", 100)))
        turns.errored(None)
    keyed = [k for k in turns._deferred if isinstance(k, str) and k.startswith("c")]
    assert len(keyed) == 16
    assert turns.close().saved == 7 + 9 + 1_600


@pytest.mark.parametrize("totals", list(itertools.permutations([1_024, 2_048, 3_072])))
@pytest.mark.parametrize("completion", list(itertools.permutations("012")))
def test_three_frames_of_one_conversation_book_in_any_completion_order(
    totals: tuple[int, ...], completion: tuple[str, ...]
) -> None:
    """Three frames of one conversation, sent back to back with any
    transcript lengths, complete in any order. As the funnel books a record
    (novel tokens at its own total, replayed ones up to it), every frame books
    all of its removals, and the conversation's baseline ends at the total of
    the newest-sent frame, so replaying it books nothing novel."""
    from headroom.proxy.conversation_savings import ConversationSavings
    from headroom.proxy.handlers.openai import _WsFrame, _WsTurnMeasures

    ledger = ConversationSavings()
    turns = _WsTurnMeasures(ledger)
    for total in totals:
        turns.sent(_WsFrame(saved=total, conversation=("c", total)))
    for n in range(3):
        turns.created(f"r{n}")
    for n in completion:
        turns.ended(f"r{n}", completed=True)
        booking = turns.take_completed()
        assert booking is not None and booking.conversation is not None
        key, cap = booking.conversation
        novel = ledger.novel(key, cap, booking.baseline, floor=booking.floor)
        assert novel is not None
        booked = novel + max(0, min(booking.saved, cap) - novel)
        assert booked == totals[int(n)], (n, totals, completion)
    assert ledger._seen["c"] == totals[-1]
    assert turns.close().saved == 0


# ── Deferred credit, overtaken frames and retries ──────────────────────

_TWO_BIG = [_message("user", _BIG), _message("user", _BIG)]
_ONE_BIG = [_message("user", _BIG)]


@pytest.mark.asyncio
async def test_an_incremental_frame_books_every_deferred_conversation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, _ten_and_one_per_million: Any
) -> None:
    """17 threads each have a frame rejected (1,024 removed each; the socket
    keeps 16 conversations deferred). An unrelated keyed frame completes, then
    an unchanged ``previous_response_id`` frame with input usage. Compression
    did not rewrite it, so it names no conversation and no single one's pair
    can price the deferred removals: it books all 17,408. It used to adopt
    one conversation's pair and book 1,024."""
    handler, ledger = _handler(monkeypatch, tmp_path)
    rejected = [_create(_ONE_BIG, thread_id=f"t{n}") for n in range(17)]
    keyed = _create(_ONE_BIG, thread_id="tK")
    incremental = _create([_message("user", "Go on.")], previous_response_id="resp_18")

    await _run_ws_session(
        handler,
        [*rejected, keyed, incremental],
        [*([_REJECTED] for _ in rejected), _completed(18, 0, 3_072), _completed(19, 2_048, 1_024)],
    )

    rows = [_row(e)[:2] for e in _rows(ledger)]
    assert rows == [(1_024, 0), (17_408, 0)]
    m = handler.metrics
    assert m.tokens_saved_total == 18_432
    assert m.new_input_saved_tokens_total == 18_432


@pytest.mark.asyncio
async def test_the_largest_deferred_cap_is_kept_apart_from_the_newest_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, _ten_and_one_per_million: Any
) -> None:
    """On one thread a 2,048-token frame is rejected, then a 1,024 one, then
    another 1,024 completes. The record is capped at the largest deferred
    total, 2,048, and the baseline is left at the newest frame's, 1,024. The
    cap used to be the newest rejected frame's, so the ledger booked 1,024."""
    handler, ledger = _handler(monkeypatch, tmp_path)

    await _run_ws_session(
        handler,
        [
            _create(_TWO_BIG, thread_id="tX"),
            _create(_ONE_BIG, thread_id="tX"),
            _create(_ONE_BIG, thread_id="tX"),
        ],
        [[_REJECTED], [_REJECTED], _completed(3, 0, 3_072)],
    )

    rows = [_row(e)[:2] for e in _rows(ledger)]
    assert rows == [(2_048, 0)]
    m = handler.metrics
    assert (m.tokens_saved_total, m.new_input_saved_tokens_total) == (2_048, 2_048)


@pytest.mark.asyncio
async def test_an_overtaken_replay_is_priced_against_the_total_it_was_sent_against(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, _ten_and_one_per_million: Any
) -> None:
    """After a 2,048 warm-up, an identical replay and then a shorter 1,024
    frame go out back to back, and the shorter one finishes first. The
    replay's removals were all made by the warm-up: all 2,048 are replayed
    ($0.008192 at the fixture rates), not 1,024 fresh and 1,024 replayed
    against the baseline the shorter frame lowered. Once the replay ends the
    baseline is the shorter frame's total, so later compaction still counts."""
    handler, ledger = _handler(monkeypatch, tmp_path)
    replay = [*_TWO_BIG, _message("user", "Which?")]

    await _run_ws_session(
        handler,
        [
            _create(_TWO_BIG, thread_id="tX"),
            _create(replay, thread_id="tX"),
            _create(_ONE_BIG, thread_id="tX"),
        ],
        [
            _completed(1, 0, 3_072),
            [_created(2)],
            [_created(3), _completed(3, 1_024, 1_024), _completed(2, 2_048, 1_024)],
        ],
        pipelined=frozenset({2}),
    )

    rows = [_row(e) for e in _rows(ledger)]
    assert [r[:2] for r in rows] == [(2_048, 0), (1_024, 1_024), (2_048, 2_048)]
    assert rows[2][2] == 0.008192
    m = handler.metrics
    assert (m.tokens_saved_total, m.new_input_saved_tokens_total) == (5_120, 2_048)
    # The replay's end lowered the baseline to the shorter frame's total.
    assert list(get_conversation_savings()._seen.values()) == [1_024]


@pytest.mark.asyncio
async def test_a_retry_after_a_rejected_frame_is_priced_as_history(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, _ten_and_one_per_million: Any
) -> None:
    """A 2,048-token frame is rejected, a shorter 1,024 one of the thread
    completes (its record books the rejected frame's removals, 2,048 fresh),
    and the original is retried. Those removals are already credited: the
    retry is all replayed ($0.008192), not 1,024 fresh again."""
    handler, ledger = _handler(monkeypatch, tmp_path)
    retry = [*_TWO_BIG, _message("user", "Which?")]

    await _run_ws_session(
        handler,
        [
            _create(_TWO_BIG, thread_id="tX"),
            _create(_ONE_BIG, thread_id="tX"),
            _create(retry, thread_id="tX"),
        ],
        [[_REJECTED], _completed(2, 0, 3_072), _completed(3, 2_048, 1_024)],
    )

    rows = [_row(e) for e in _rows(ledger)]
    assert [r[:2] for r in rows] == [(2_048, 0), (2_048, 2_048)]
    assert rows[1][2] == 0.008192
    m = handler.metrics
    assert (m.tokens_saved_total, m.new_input_saved_tokens_total) == (4_096, 2_048)


@pytest.mark.asyncio
async def test_scope_savings_ride_with_the_frame_whose_response_ends(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, _ten_and_one_per_million: Any
) -> None:
    """Main's ``drain_scope_savings`` (what an extension recorded on the
    socket) reaches the per-frame outcome: the row recorded while frame 1 was
    sent is on frame 1's outcome, frame 2's on frame 2's, each once, beside the
    frame's own conversation figures."""
    from headroom.proxy.savings_attribution import from_tags, record_scope_savings

    handler, ledger = _handler(monkeypatch, tmp_path)
    scope: dict[str, Any] = {"type": "websocket"}
    sent: list[str] = []

    def observe(url: str, headers: dict[str, str], payload: str) -> None:
        sent.append(payload)
        record_scope_savings(scope, f"keepalive_{len(sent)}", usd=float(len(sent)))

    handler.ws_upstream_observers = [observe]
    outcomes: list[Any] = []
    real = handler._record_request_outcome

    async def capture(outcome: Any) -> None:
        outcomes.append(outcome)
        await real(outcome)

    handler._record_request_outcome = capture

    await _run_ws_session(
        handler,
        [_create(_ONE_BIG, thread_id="tX"), _create(_TWO_BIG, thread_id="tX")],
        [_completed(1, 0, 3_072), _completed(2, 1_024, 2_048)],
        scope=scope,
    )

    assert [outcome.conversation_tokens_saved for outcome in outcomes] == [1_024, 2_048]
    assert [
        [row["source"] for row in from_tags(o.tags) if row["source"].startswith("keepalive")]
        for o in outcomes
    ] == [["keepalive_1"], ["keepalive_2"]]
    assert scope["state"]["headroom_savings_attribution"] == []
    assert [_row(e)[:2] for e in _rows(ledger)] == [(1_024, 0), (2_048, 1_024)]


@pytest.mark.asyncio
async def test_a_retry_after_an_incremental_frame_booked_two_threads_is_replayed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, _ten_and_one_per_million: Any
) -> None:
    """Threads a and b each have a 1,024-token frame rejected. An unchanged
    ``previous_response_id`` frame completes with no key, so it books both
    (2,048 new), each priced against its own thread's credit. Retrying a's
    transcript is then all replayed: it used to book 1,024 new again, 3,072
    new for 2,048 removed."""
    handler, ledger = _handler(monkeypatch, tmp_path)

    await _run_ws_session(
        handler,
        [
            _create(_ONE_BIG, thread_id="tA"),
            _create(_ONE_BIG, thread_id="tB"),
            _create([_message("user", "Go on.")], previous_response_id="resp_9"),
            _create(_ONE_BIG, thread_id="tA"),
        ],
        [[_REJECTED], [_REJECTED], _completed(3, 0, 3_072), _completed(4, 1_024, 1_024)],
    )

    rows = [_row(e) for e in _rows(ledger)]
    assert [r[:2] for r in rows] == [(2_048, 0), (1_024, 1_024)]
    m = handler.metrics
    assert (m.tokens_saved_total, m.new_input_saved_tokens_total) == (3_072, 2_048)


@pytest.mark.asyncio
async def test_a_socket_that_closes_with_a_frame_outstanding_holds_nothing_for_the_reconnect(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, _ten_and_one_per_million: Any
) -> None:
    """After a 2,048 warm-up an identical replay and a compacted 1,024 frame go
    out together and the shorter one completes. The socket closes before the
    replay ends. The credit held for that replay dies with the socket: on the
    reconnect (same thread) a 2,048 transcript is 1,024 new, compared with
    the compacted baseline of 1,024."""
    handler, ledger = _handler(monkeypatch, tmp_path)
    replay = [*_TWO_BIG, _message("user", "Which?")]

    await _run_ws_session(
        handler,
        [
            _create(_TWO_BIG, thread_id="tX"),
            _create(replay, thread_id="tX"),
            _create(_ONE_BIG, thread_id="tX"),
        ],
        [_completed(1, 0, 3_072), [_created(2)], [_created(3), _completed(3, 1_024, 1_024)]],
        pipelined=frozenset({2}),
    )
    await _run_ws_session(
        handler,
        [_create([*_TWO_BIG, _message("user", "More.")], thread_id="tX")],
        [_completed(4, 1_024, 2_048)],
    )

    rows = [_row(e) for e in _rows(ledger)]
    assert [r[:2] for r in rows] == [(2_048, 0), (1_024, 1_024), (2_048, 1_024)]
    m = handler.metrics
    assert (m.tokens_saved_total, m.new_input_saved_tokens_total) == (5_120, 3_072)


@pytest.mark.asyncio
async def test_a_frame_sent_after_a_compaction_is_new_while_the_replay_is_outstanding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, _ten_and_one_per_million: Any
) -> None:
    """The same order on one socket: after the compacted frame completes, a
    2,048 transcript goes out and completes while the overtaken replay is
    still outstanding. The replay's credit prices only the replay: the new
    frame is compared with the compacted baseline, so 1,024 of it is new."""
    handler, ledger = _handler(monkeypatch, tmp_path)
    replay = [*_TWO_BIG, _message("user", "Which?")]

    await _run_ws_session(
        handler,
        [
            _create(_TWO_BIG, thread_id="tX"),
            _create(replay, thread_id="tX"),
            _create(_ONE_BIG, thread_id="tX"),
            _create([*_TWO_BIG, _message("user", "More.")], thread_id="tX"),
        ],
        [
            _completed(1, 0, 3_072),
            [_created(2)],
            [_created(3), _completed(3, 1_024, 1_024)],
            [_created(4), _completed(4, 1_024, 2_048)],
        ],
        pipelined=frozenset({2}),
    )

    rows = [_row(e) for e in _rows(ledger)]
    assert [r[:2] for r in rows] == [(2_048, 0), (1_024, 1_024), (2_048, 1_024)]
    m = handler.metrics
    assert (m.tokens_saved_total, m.new_input_saved_tokens_total) == (5_120, 3_072)


@pytest.mark.asyncio
async def test_a_frame_sent_before_the_compaction_ends_is_new_against_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, _ten_and_one_per_million: Any
) -> None:
    """As above, but the 2,048 transcript goes out with the replay and the
    compacted frame, before the compaction completes. It still completes
    after the compaction, with the replay outstanding: it is compared with
    the compacted baseline, so 1,024 of it is new, as if it had been sent
    after the compaction ended."""
    handler, ledger = _handler(monkeypatch, tmp_path)
    replay = [*_TWO_BIG, _message("user", "Which?")]

    await _run_ws_session(
        handler,
        [
            _create(_TWO_BIG, thread_id="tX"),
            _create(replay, thread_id="tX"),
            _create(_ONE_BIG, thread_id="tX"),
            _create([*_TWO_BIG, _message("user", "More.")], thread_id="tX"),
        ],
        [
            _completed(1, 0, 3_072),
            [_created(2)],
            [_created(3), _completed(3, 1_024, 1_024)],
            [_created(4), _completed(4, 1_024, 2_048)],
        ],
        pipelined=frozenset({2, 3}),
    )

    rows = [_row(e) for e in _rows(ledger)]
    assert [r[:2] for r in rows] == [(2_048, 0), (1_024, 1_024), (2_048, 1_024)]
    m = handler.metrics
    assert (m.tokens_saved_total, m.new_input_saved_tokens_total) == (5_120, 3_072)


@pytest.mark.asyncio
async def test_a_late_completion_keeps_the_credit_a_retry_was_sent_against(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, _ten_and_one_per_million: Any
) -> None:
    """The 12-19 review: a 1,024 response stays pending, a 2,048 frame is
    rejected, a 1,024 frame completes (booking the rejected frame's 2,048 and
    leaving the conversation at 2,048), and the 2,048 retry goes out. The
    older response then completes: it restores a baseline the retry was
    already sent against, so the retry replays all 2,048 and books none new (2,048 replayed, 0 fresh)."""
    handler, ledger = _handler(monkeypatch, tmp_path)

    await _run_ws_session(
        handler,
        [
            _create(_ONE_BIG, thread_id="tX"),
            _create(_TWO_BIG, thread_id="tX"),
            _create([*_ONE_BIG, _message("user", "Which?")], thread_id="tX"),
            _create(_TWO_BIG, thread_id="tX"),
        ],
        [
            [_created(1)],
            [_REJECTED],
            [_created(3), _completed(3, 0, 3_072)],
            [_completed(1, 0, 1_024), _created(4), _completed(4, 2_048, 1_024)],
        ],
    )

    rows = [_row(e) for e in _rows(ledger)]
    assert [r[:2] for r in rows] == [(2_048, 0), (1_024, 1_024), (2_048, 2_048)]
    m = handler.metrics
    assert (m.tokens_saved_total, m.new_input_saved_tokens_total) == (5_120, 2_048)


@pytest.mark.asyncio
async def test_a_late_completion_keeps_the_credit_an_incremental_record_left(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, _ten_and_one_per_million: Any
) -> None:
    """The 12-19 review, second round: A (1,024), B (2,048) and C (1,024) of
    one conversation are sent and bound. C completes, B fails, and an
    unchanged incremental frame completes with usage: it names no
    conversation, so it books B's deferred 2,048 as a part and leaves the
    conversation at 2,048. The 2,048 retry goes out against that credit. A then
    completes: it restores what the incremental record left, not C's 1,024,
    so the retry replays all 2,048 and books none new (2,048 replayed, 0 fresh)."""
    handler, ledger = _handler(monkeypatch, tmp_path)

    await _run_ws_session(
        handler,
        [
            _create(_ONE_BIG, thread_id="tX"),
            _create(_TWO_BIG, thread_id="tX"),
            _create([*_ONE_BIG, _message("user", "Which?")], thread_id="tX"),
            _create([_message("user", "Go on.")], previous_response_id="resp_3"),
            _create(_TWO_BIG, thread_id="tX"),
        ],
        [
            [_created(1)],
            [_created(2)],
            [_created(3), _completed(3, 0, 3_072), _ended(2, "failed")],
            [_created(4), _completed(4, 0, 500)],
            [_completed(1, 0, 1_024), _created(5), _completed(5, 2_048, 1_024)],
        ],
        pipelined=frozenset({1, 2}),
    )

    rows = [_row(e) for e in _rows(ledger)]
    assert [r[:2] for r in rows] == [(1_024, 0), (2_048, 1_024), (1_024, 1_024), (2_048, 2_048)]
    m = handler.metrics
    assert (m.tokens_saved_total, m.new_input_saved_tokens_total) == (6_144, 2_048)
