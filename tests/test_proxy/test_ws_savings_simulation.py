"""Every order a Responses WebSocket session can send and end its frames in.

``_WsTurnMeasures`` hands each completion a record (cap, baseline, hold) and
``ConversationSavings.novel`` prices it, exactly as ``handle_openai_responses_ws``
and ``emit_request_outcome`` do. Rather than one test per ordering found in
review, this drives random schedules of 2-4 frames over one or two
conversations (warm or cold start, totals that grow, repeat or compact) through
sends, responses created, completed with usage, ended without it, rejected, and
errored after their response was created, in every interleaving the protocol
allows, and checks what the ledger ends up with:

1. no credit is lost: the fresh total is at least the highest total booked
   less the starting baseline;
2. no credit is booked twice: the fresh total is at most the same sum taken in
   send order, one frame at a time;
3. the baseline ends between the newest booked frame's total and the highest;
4. a transcript that only grows books each removed token once, in any order;
5. frames that never overlap and never fail book exactly the send-order figures,
   so a later compaction still counts as fresh.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from headroom.proxy.conversation_savings import ConversationSavings
from headroom.proxy.handlers.openai import _WsFrame, _WsTurnMeasures

_SCHEDULES = 6_000


@dataclass
class _Spec:
    conv: str
    total: int
    end: str  # complete | incomplete | reject | error
    resolved_at: int = -1  # step at which the frame was resolved
    booked: bool = False


@dataclass
class _Run:
    ledger: ConversationSavings = field(default_factory=ConversationSavings)
    # (conversation, cap, fresh, replayed) per record
    records: list[tuple[str, int, int, int]] = field(default_factory=list)
    last_record: dict[str, int] = field(default_factory=dict)  # conv -> step of its last record


def _schedule(rng: random.Random) -> tuple[list[_Spec], dict[str, int], list[tuple[str, int]]]:
    n = rng.randint(2, 4)
    convs = ["a", "b"][: rng.randint(1, 2)]
    specs = [
        _Spec(
            rng.choice(convs),
            rng.choice([1_024, 2_048, 2_048, 3_072]),
            rng.choice(["complete", "complete", "complete", "incomplete", "reject", "error"]),
        )
        for _ in range(n)
    ]
    start = {c: rng.choice([0, 0, 2_048]) for c in convs}
    # A random interleaving of each frame's steps, in the order the protocol allows.
    sent = 0
    done: set[int] = set()
    made: set[int] = set()  # frames whose response was created, or that were rejected
    steps: list[tuple[str, int]] = []
    while len(done) < n:
        options: list[tuple[str, int]] = []
        if sent < n:
            options.append(("send", sent))
        for i in range(sent):
            if i in done:
                continue
            oldest_unbound = all(j in made for j in range(i))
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
    return specs, start, steps


def _play(specs: list[_Spec], start: dict[str, int], steps: list[tuple[str, int]]) -> _Run:
    run, turns = _Run(), _WsTurnMeasures()
    for conv, total in start.items():
        if total:
            run.ledger.novel(conv, total)
    for step, (op, i) in enumerate(steps):
        spec = specs[i]
        rid = f"r{i}"
        if op == "send":
            turns.sent(_WsFrame(saved=spec.total, conversation=(spec.conv, spec.total)))
        elif op == "created":
            turns.created(rid)
        elif op == "reject":
            turns.errored(None)
            spec.resolved_at = step
        elif spec.end == "error":
            turns.errored(rid)
            turns.ended(rid, completed=False)  # its late terminal event
            spec.resolved_at = step
        elif spec.end == "incomplete":
            turns.ended(rid, completed=False)
            spec.resolved_at = step
        else:
            turns.ended(rid, completed=True)
            spec.resolved_at = step
            booking = turns.take_completed()
            assert booking is not None and booking.conversation is not None
            key, cap = booking.conversation
            novel = run.ledger.novel(key, cap, booking.baseline, hold=booking.hold)
            assert novel is not None
            replayed = max(0, min(booking.saved, cap) - novel)
            run.records.append((key, cap, novel, replayed))
            run.last_record[key] = step
    for spec in specs:
        # Booked: resolved before its conversation's last record (or is it).
        spec.booked = spec.resolved_at <= run.last_record.get(spec.conv, -1)
    return run


def _check(specs: list[_Spec], start: dict[str, int], steps: list[tuple[str, int]]) -> str | None:
    run = _play(specs, start, steps)
    for conv, begin in start.items():
        booked = [s for s in specs if s.conv == conv and s.booked]
        fresh = sum(f for c, _cap, f, _r in run.records if c == conv)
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
        left = run.ledger._seen.get(conv)
        newest = booked[-1].total
        if left is None or not newest <= left <= max(peak, begin):
            return f"{conv}: baseline {left} outside [{newest}, {max(peak, begin)}]"
        totals = [begin, *(s.total for s in booked)]
        if all(a <= b for a, b in zip(totals, totals[1:], strict=False)) and (
            fresh != max(0, peak - begin) or left != max(peak, begin)
        ):
            return f"{conv}: a growing transcript books {fresh}, baseline {left}, not {peak}"
    return None


def _sequential(rng: random.Random) -> list[str] | None:
    n = rng.randint(2, 5)
    run, turns, previous = _Run(), _WsTurnMeasures(), rng.choice([0, 2_048])
    if previous:
        run.ledger.novel("c", previous)
    for i in range(n):
        total = rng.choice([1_024, 2_048, 3_072])
        turns.sent(_WsFrame(saved=total, conversation=("c", total)))
        turns.created(f"r{i}")
        turns.ended(f"r{i}", completed=True)
        booking = turns.take_completed()
        assert booking is not None and booking.conversation is not None
        key, cap = booking.conversation
        novel = run.ledger.novel(key, cap, booking.baseline, hold=booking.hold)
        if (novel, run.ledger._seen["c"]) != (max(0, total - previous), total):
            return [
                f"turn {i}: total {total} after {previous} booked {novel}, left {run.ledger._seen['c']}"
            ]
        previous = total
    return None


def test_no_ordering_loses_or_repeats_a_removal() -> None:
    rng = random.Random(4815)
    bad: list[str] = []
    for n in range(_SCHEDULES):
        specs, start, steps = _schedule(rng)
        problem = _check(specs, start, steps)
        if problem:
            bad.append(
                f"#{n} {problem} {[(s.conv, s.total, s.end) for s in specs]} {start} {steps}"
            )
    assert not bad, f"{len(bad)} of {_SCHEDULES} schedules: {bad[:3]}"


def test_frames_that_never_overlap_book_each_compaction_as_it_comes() -> None:
    rng = random.Random(4816)
    bad = [p for _ in range(2_000) if (p := _sequential(rng))]
    assert not bad, bad[:3]
