"""Every order a Responses WebSocket session can send and end its frames in.

``_WsTurnMeasures`` hands each completion a record (cap, baseline, floor, parts)
and ``ConversationSavings.novel`` prices it, as ``handle_openai_responses_ws``
and ``emit_request_outcome`` do. Rather than one test per ordering found in
review, this drives random schedules of 2-5 frames over one to three
conversations (warm or cold start; totals that grow, repeat or compact; frames
that are keyed, unchanged incremental ones with no conversation, or rewritten
with no key) through sends, responses created, completed with usage, ended
without it, rejected, and errored after their response was created, in every
interleaving the protocol allows. Some schedules close the socket with frames
outstanding and go on with a fresh ``_WsTurnMeasures`` over the same
``ConversationSavings``, as a reconnect does. They check what the ledger ends
up with:

1. no credit is lost: a conversation's fresh total is at least the highest
   total booked less the starting baseline;
2. no credit is booked twice: it is at most the same sum taken in send order,
   one frame at a time (so a retry after an unkeyed record books nothing new);
3. the baseline ends where ``_expected_left`` says, worked out from the schedule
   alone: the newest-sent ended frame's total when it completes, else what the
   last record of any kind left, and never less than the deferred credit that
   record booked; nothing held for a frame a closed socket never answered;
4. a transcript that only grows books each removed token once, in any order;
5. frames that never overlap and never fail book exactly the send-order figures,
   so a later compaction still counts as fresh.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

import pytest

from headroom.proxy.conversation_savings import ConversationSavings
from headroom.proxy.handlers.openai import _WS_MALFORMED_LANE, _WsFrame, _WsTurnMeasures

_SCHEDULES = 8_000
_MALFORMED = "not valid!"


@dataclass
class _Spec:
    conv: str | None  # None: the frame names no conversation
    total: int
    end: str  # complete | incomplete | reject | error
    kind: str = "keyed"  # keyed | unchanged | unkeyed
    lane: str | None = None  # stream_id; _MALFORMED: one upstream refuses
    resolved_at: int = -1  # step at which the frame was resolved
    booked: bool = False


@dataclass
class _Run:
    ledger: ConversationSavings = field(default_factory=ConversationSavings)
    fresh: dict[str, int] = field(default_factory=dict)  # conversation -> fresh tokens
    records: dict[str, list[int]] = field(default_factory=dict)  # conversation -> steps
    closes: list[int] = field(default_factory=list)  # steps at which the socket closed
    left: dict[str, int] = field(default_factory=dict)  # baseline each record left


def _frame(spec: _Spec) -> _WsFrame:
    if spec.kind == "unchanged":
        return _WsFrame()  # nothing rewritten: it names no conversation
    if spec.kind == "unkeyed":
        return _WsFrame(saved=spec.total, conversation=(None, 0))
    return _WsFrame(saved=spec.total, conversation=(spec.conv, spec.total))


def _phase(
    rng: random.Random, specs: list[_Spec], first: int, close: bool
) -> list[tuple[str, int]]:
    """A random interleaving of ``specs[first:]``'s steps in the order the
    protocol allows; with ``close`` it stops early, frames outstanding."""
    n = len(specs)
    sent, done, made = first, set(), set()  # made: response created, or rejected
    steps: list[tuple[str, int]] = []
    stop = rng.randint(1, 3 * (n - first)) if close else None
    while len(done) < n - first and (stop is None or len(steps) < stop):
        options: list[tuple[str, int]] = []
        if sent < n:
            options.append(("send", sent))
        for i in range(first, sent):
            if i in done:
                continue
            oldest_unbound = all(
                j in made for j in range(first, i) if specs[j].lane == specs[i].lane
            )
            if i not in made and oldest_unbound:
                options.append(("reject" if specs[i].end == "reject" else "created", i))
            elif i in made and specs[i].end != "reject":
                options.append(("end", i))
        op, i = rng.choice(options)
        steps.append((op, i))
        if op == "send":
            sent += 1
        elif op in ("created", "reject"):
            made.add(i)
            if op == "reject":
                done.add(i)
        else:
            done.add(i)
    return steps


def _schedule(
    rng: random.Random, lanes: random.Random | None = None
) -> tuple[list[_Spec], dict[str, int], list[tuple[str, int]]]:
    convs = ["a", "b", "c"][: rng.randint(1, 3)]
    n = rng.randint(2, 5)
    specs = [
        _Spec(
            rng.choice(convs),
            rng.choice([1_024, 2_048, 2_048, 3_072]),
            rng.choice(["complete", "complete", "complete", "incomplete", "reject", "error"]),
            rng.choice(["keyed"] * 5 + ["unchanged", "unkeyed"]),
        )
        for _ in range(n)
    ]
    for spec in specs:
        if spec.kind != "keyed":
            spec.conv = None
        if lanes is not None:
            spec.lane = lanes.choice([None, "x", "y", "z", _MALFORMED])
            if spec.lane == _MALFORMED:
                spec.end = "reject"  # upstream refuses it: no response is ever created
    start = {c: rng.choice([0, 0, 2_048]) for c in convs}
    cut = rng.randint(1, n - 1) if rng.random() < 0.3 else n  # a reconnect splits here
    steps = _phase(rng, specs[:cut], 0, close=cut < n)
    if cut < n:
        steps.append(("close", -1))
        steps += _phase(rng, specs, cut, close=False)
    return specs, start, steps


def _book(run: _Run, booking: _WsFrame, step: int) -> None:
    """``emit_request_outcome``'s pricing of one record."""
    if booking.conversation is not None and booking.conversation[0] is not None:
        key, cap = booking.conversation
        novel = run.ledger.novel(key, cap, booking.baseline, floor=booking.floor)
        assert novel is not None
        parts: list[Any] = [(key, novel)]
        run.left[key] = run.ledger._seen[key]
    else:
        parts = []
        for key, cap, baseline, floor, _saved in booking.parts:
            parts.append((key, run.ledger.novel(key, cap, baseline, floor=floor)))
            run.left[key] = run.ledger._seen[key]
    for key, novel in parts:
        run.fresh[key] = run.fresh.get(key, 0) + novel
        run.records.setdefault(key, []).append(step)


def _untagged(specs: list[_Spec], unbound: list[int], i: int) -> bool:
    """Whether a gateway that does not echo stream_id leaves ``i``'s created
    (or rejection) unambiguous: it is the oldest outstanding frame on the
    default lane, or every outstanding frame (malformed lanes aside, which
    never get a response) is on its one lane."""
    live = [j for j in unbound if specs[j].lane != _MALFORMED]
    lanes = {specs[j].lane for j in live}
    if None in lanes:
        return next(j for j in live if specs[j].lane is None) == i
    return len(lanes) == 1 and live[0] == i


def _untagged_error(specs: list[_Spec], outstanding: list[int], i: int) -> bool:
    """Whether an untagged standalone error reads as ``i``'s rejection: it
    belongs to the default lane whenever a default-lane frame is outstanding
    (queued or running), else to the one lane everything outstanding is on."""
    live = [j for j in outstanding if specs[j].lane != _MALFORMED]
    lanes = {specs[j].lane for j in live}
    if None in lanes:
        return specs[i].lane is None
    return len(lanes) == 1 and specs[i].lane in lanes


def _untagged_running_error(
    specs: list[_Spec], outstanding: list[int], unbound: list[int], i: int
) -> bool:
    """Whether an error with neither response id nor lane reads as failing the
    running response ``i``: its lane is the default one while any default-lane
    frame is outstanding (else the one lane outstanding), no frame is still
    queued there, and ``i`` is that lane's oldest outstanding frame."""
    live = [j for j in outstanding if specs[j].lane != _MALFORMED]
    lanes = {specs[j].lane for j in live}
    lane = None if None in lanes else next(iter(lanes)) if len(lanes) == 1 else _MALFORMED
    return (
        specs[i].lane == lane
        and not any(specs[j].lane == lane for j in unbound)
        and next(j for j in live if specs[j].lane == lane) == i
    )


def _play(
    specs: list[_Spec], start: dict[str, int], steps: list[tuple[str, int]], untag: bool = False
) -> _Run:
    run = _Run()
    unbound: list[int] = []  # sent, response not yet created or rejected
    outstanding: list[int] = []  # sent, not yet resolved
    for conv, total in start.items():
        if total:
            run.ledger.novel(conv, total)
    turns = _WsTurnMeasures(run.ledger)
    for step, (op, i) in enumerate(steps):
        if op == "close":
            turns = _WsTurnMeasures(run.ledger)  # a reconnect: nothing carries over
            run.closes.append(step)
            unbound.clear()
            outstanding.clear()
            continue
        spec, rid = specs[i], f"r{i}"
        lane = spec.lane
        if op == "send":
            unbound.append(i)
            outstanding.append(i)
        elif op in ("created", "reject"):
            if op == "created" and untag and _untagged(specs, unbound, i):
                lane = None  # the gateway drops stream_id; nothing else could be meant
            unbound.remove(i)
        if op == "send":
            turns.sent(_frame(spec), _WS_MALFORMED_LANE if lane == _MALFORMED else lane)
        elif op == "created":
            turns.created(rid, lane)
        elif op == "reject":
            if lane == _MALFORMED:  # upstream names no lane for a stream_id it refuses
                turns.errored(None, None, "invalid_stream_id")
            elif untag and _untagged_error(specs, outstanding, i):
                turns.errored(None)
            else:
                turns.errored(None, lane)
            spec.resolved_at = step
        elif spec.end == "error":
            if untag and _untagged_running_error(specs, outstanding, unbound, i):
                turns.errored(None)  # no response id and no lane: only the reading names it
            else:
                turns.errored(rid, lane)
            turns.ended(rid, completed=False, lane=lane)  # its late terminal event
            spec.resolved_at = step
        elif spec.end == "incomplete":
            turns.ended(rid, completed=False, lane=lane)
            spec.resolved_at = step
        else:
            turns.ended(rid, completed=True, lane=lane)
            spec.resolved_at = step
            booking = turns.take_completed()
            assert booking is not None
            _book(run, booking, step)
        if spec.resolved_at == step:
            outstanding.remove(i)
    for spec in specs:
        # Booked: it completed, or a record of its conversation followed it on
        # the same socket (a close drops what no record had taken).
        spec.booked = (
            spec.conv is not None
            and spec.resolved_at >= 0
            and (
                spec.end == "complete"
                or any(
                    spec.resolved_at < r and not any(spec.resolved_at < c < r for c in run.closes)
                    for r in run.records.get(spec.conv, [])
                )
            )
        )
    return run


def _expected_left(
    specs: list[_Spec], start: dict[str, int], steps: list[tuple[str, int]]
) -> dict[str, int]:
    """The baseline each conversation ends at, from the schedule alone.

    Nothing here reads the code under test: a record that prices a conversation
    leaves ``max(base, deferred credit)``. ``base`` is the frame's own total when
    it is the newest-sent frame of the conversation to have ended on the socket,
    else what the last record of any kind (keyed, or an unkeyed one booking
    deferred parts) left. The deferred credit is the largest total among the
    conversation's frames that ended without a record, since the last record
    that could book them; a keyed record books its own conversation's, an
    unkeyed one every conversation's. A close drops both.
    """
    credit = {c: t for c, t in start.items() if t}
    newest: dict[str, int] = {}  # conversation -> newest-sent frame ended on this socket
    deferred: dict[str, int] = {}  # conversation -> largest total ended without a record
    for op, i in steps:
        spec = specs[i] if i >= 0 else None
        if op == "close":
            newest, deferred = {}, {}
        elif op in ("reject", "end") and spec is not None:
            if spec.conv is not None:
                newest[spec.conv] = max(newest.get(spec.conv, -1), i)
            if spec.end == "complete" and op == "end":
                if spec.kind == "keyed":
                    held = spec.total if newest[spec.conv] == i else credit.get(spec.conv, 0)
                    credit[spec.conv] = max(held, deferred.pop(spec.conv, 0))
                else:  # no conversation of its own: it books every deferred one
                    for conv, cap in deferred.items():
                        credit[conv] = max(credit.get(conv, 0), cap)
                    deferred = {}
            elif spec.conv is not None:
                deferred[spec.conv] = max(deferred.get(spec.conv, 0), spec.total)
    return credit


def _check(
    specs: list[_Spec], start: dict[str, int], steps: list[tuple[str, int]], untag: bool = False
) -> str | None:
    run = _play(specs, start, steps, untag)
    for conv, begin in start.items():
        booked = [s for s in specs if s.conv == conv and s.booked]
        fresh = run.fresh.get(conv, 0)
        if not booked:
            continue
        peak = max(s.total for s in booked)
        chain, previous = 0, begin
        for s in booked:  # send order: ``specs`` is in send order
            chain += max(0, s.total - previous)
            previous = s.total
        if fresh < max(0, peak - begin):
            return f"{conv}: lost credit, fresh {fresh} < {max(0, peak - begin)}"
        if fresh > max(chain, max(0, peak - begin)):
            return f"{conv}: booked twice, fresh {fresh} > send-order {chain}"
        expected = _expected_left(specs, start, steps).get(conv)
        left = run.ledger._seen.get(conv)
        if left != expected:
            return f"{conv}: baseline {left}, the last record left {expected}"
        totals = [begin, *(s.total for s in booked)]
        if all(a <= b for a, b in zip(totals, totals[1:], strict=False)) and (
            fresh != max(0, peak - begin) or left != max(peak, begin)
        ):
            return f"{conv}: a growing transcript books {fresh}, baseline {left}, not {peak}"
    return None


def _sequential(rng: random.Random) -> list[str] | None:
    n = rng.randint(2, 5)
    ledger, previous = ConversationSavings(), rng.choice([0, 2_048])
    turns = _WsTurnMeasures(ledger)
    if previous:
        ledger.novel("c", previous)
    for i in range(n):
        total = rng.choice([1_024, 2_048, 3_072])
        turns.sent(_WsFrame(saved=total, conversation=("c", total)))
        turns.created(f"r{i}")
        turns.ended(f"r{i}", completed=True)
        booking = turns.take_completed()
        assert booking is not None and booking.conversation is not None
        key, cap = booking.conversation
        novel = ledger.novel(key, cap, booking.baseline, floor=booking.floor)
        if (novel, ledger._seen["c"]) != (max(0, total - previous), total):
            return [
                f"turn {i}: total {total} after {previous} booked {novel}, left {ledger._seen['c']}"
            ]
        previous = total
    return None


@pytest.mark.parametrize(
    "seed", [4815, 4817, 4819], ids=["one-lane", "stream-id-lanes", "untagged-gateway"]
)
def test_no_ordering_loses_or_repeats_a_removal(seed: int) -> None:
    """One lane, or frames spread over the default lane, three named lanes and
    a malformed stream_id, whose events interleave across lanes. With the
    untagged gateway the events drop stream_id wherever the pairing is
    unambiguous (``_untagged``), and the same invariants hold."""
    rng = random.Random(seed)
    lanes = random.Random(seed + 1) if seed != 4815 else None
    untag = seed == 4819
    bad: list[str] = []
    for n in range(_SCHEDULES):
        specs, start, steps = _schedule(rng, lanes)
        problem = _check(specs, start, steps, untag)
        if problem:
            bad.append(
                f"#{n} {problem} {[(s.conv, s.total, s.end, s.kind, s.lane) for s in specs]} {start} {steps}"
            )
    assert not bad, f"{len(bad)} of {_SCHEDULES} schedules: {bad[:3]}"


def test_frames_that_never_overlap_book_each_compaction_as_it_comes() -> None:
    rng = random.Random(4816)
    bad = [p for _ in range(2_000) if (p := _sequential(rng))]
    assert not bad, bad[:3]
