"""Return just the matching lines, or a line range, of a retrieved original.

Opt-in with ``HEADROOM_CCR_SLICE=1``, which adds optional arguments to
``headroom_retrieve``. A call with only ``hash`` returns what it always has.

Line numbers count the original's ``\\n``-separated lines, from 1. A long line
(a compact JSON document) is shown as excerpts, addressed by character offset.
``query`` is plain text matched without case, never a regular expression.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from typing import Any

#: Most characters of original text one partial reply returns.
MAX_CHARS = 100_000
#: A longer line is shown as excerpts.
LONG_LINE_CHARS = 1000
#: Characters shown on each side of a match inside a long line.
EXCERPT_CHARS = 300
MAX_QUERY_CHARS = 512
DEFAULT_CONTEXT_LINES = 3
MAX_CONTEXT_LINES = 50

SLICE_PROPERTIES: dict[str, dict[str, str]] = {
    "query": {"type": "string", "description": "Return only lines containing this text."},
    "context_lines": {"type": "integer", "description": "Lines around each match (default 3)."},
    "start_line": {"type": "integer", "description": "First line to return, from 1."},
    "end_line": {"type": "integer", "description": "Last line to return."},
}
SLICE_DESCRIPTION = " Pass query or start_line/end_line to get only that part of a large one."


def slicing_enabled() -> bool:
    return os.getenv("HEADROOM_CCR_SLICE", "").strip() == "1"


def _number(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:  # model output: "²" and a 5000-digit string both pass isdigit()
        return int(value) if isinstance(value, int | str) else None
    except ValueError:
        return None


def _excerpts(line: str, pattern: re.Pattern[str]) -> Iterator[tuple[int, int]]:
    """Spans of ``line`` around each match, overlapping ones merged."""
    span: tuple[int, int] | None = None
    for match in pattern.finditer(line):
        start = max(match.start() - EXCERPT_CHARS, 0)
        end = min(match.end() + EXCERPT_CHARS, len(line))
        if span and start <= span[1]:
            span = (span[0], end)
            continue
        if span:
            yield span
        span = (start, end)
    if span:
        yield span


def _pieces(
    lines: list[str], wanted: list[int], matched: set[int], pattern: re.Pattern[str] | None
) -> Iterator[tuple[int, str]]:
    """``(line index, labelled text)`` for every piece of the reply."""
    for i in wanted:
        line = lines[i].rstrip("\r")
        number = i + 1
        if pattern is None or len(line) <= LONG_LINE_CHARS:  # a range asks for whole lines
            yield i, f"{number}: {line}\n"
        elif i in matched:
            for start, end in _excerpts(line, pattern):
                yield i, f"{number} (chars {start + 1}-{end} of {len(line)}): {line[start:end]}\n"
        else:
            head = line[:EXCERPT_CHARS]
            yield i, f"{number} (chars 1-{len(head)} of {len(line)}): {head}\n"


def slice_original(original: str, arguments: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The part of ``original`` the call asked for, and what was left out.

    Returns ``(content, notes)``. ``notes`` is empty when the call asked for
    no part and ``content`` is the whole original.
    """
    query = arguments.get("query")
    query = query[:MAX_QUERY_CHARS] if isinstance(query, str) and query else None
    start = _number(arguments.get("start_line"))
    end = _number(arguments.get("end_line"))
    if query is None and start is None and end is None:
        return original, {}

    lines = original.split("\n")
    if len(lines) > 1 and not lines[-1]:
        del lines[-1]
    total = len(lines)
    first = max((start or 1) - 1, 0)
    last = total if end is None else min(max(end, 0), total)
    in_range = range(first, max(first, last))
    notes: dict[str, Any] = {"total_lines": total}

    pattern = None
    matched: set[int] = set()
    if query is None:
        wanted = list(in_range)
    else:
        pattern = re.compile(re.escape(query), re.IGNORECASE)
        matches = 0
        for i, line in enumerate(lines):
            found = sum(1 for _ in pattern.finditer(line))
            if found:
                matches += found
                matched.add(i)
        notes.update(matching_lines=len(matched), matches=matches)
        context = _number(arguments.get("context_lines"))
        context = DEFAULT_CONTEXT_LINES if context is None else max(context, 0)
        context = min(context, MAX_CONTEXT_LINES)
        wanted = []
        upto = 0
        for i in sorted(matched):
            if len(wanted) > MAX_CHARS // 4:  # more than any reply can hold
                break
            if i in in_range:
                wanted.extend(range(max(i - context, upto), min(i + context + 1, total)))
                upto = max(upto, min(i + context + 1, total))

    parts: list[str] = []
    used = 0
    shown: set[int] = set()
    stopped_at: int | None = None
    cut: set[int] = set()
    previous = -1
    for i, piece in _pieces(lines, wanted, matched, pattern):
        if previous >= 0 and i > previous + 1:
            piece = "...\n" + piece
        if used + len(piece) > MAX_CHARS:
            stopped_at = i
            if not parts:  # one line larger than the limit
                parts.append(piece[:MAX_CHARS])
                shown.add(i)
                cut.add(i)
            elif i in shown:  # stopped between two excerpts of one line
                cut.add(i)
            break
        parts.append(piece)
        used += len(piece)
        shown.add(i)
        previous = i

    if pattern is not None:  # long lines are shown as excerpts
        cut |= {i for i in shown if len(lines[i].rstrip("\r")) > LONG_LINE_CHARS}
    notes["lines_shown"] = len(shown)
    notes["lines_shortened"] = len(cut)
    notes["lines_not_shown"] = total - len(shown)
    said = []
    if query is not None:
        notes["matching_lines_shown"] = len(matched & shown)
        said.append(f"Searched all {total} lines; {len(matched)} contain the text.")
        if not matched:
            said.append(
                "This does not show the information is absent: it may be worded differently."
            )
        elif not wanted:
            said.append("None of them is in the line range asked for.")
    if stopped_at is not None:
        said.append(f"Stopped at the {MAX_CHARS}-character limit, at line {stopped_at + 1}.")
        # A line the reply could not finish would only be cut again.
        resume = stopped_at + 2 if stopped_at in cut else stopped_at + 1
        if resume <= total:
            said.append(f"Continue with start_line={resume}.")
    if cut:
        said.append(f"{len(cut)} long line(s) are shown only in part.")
    said.append("Call with only the hash for the whole original.")
    notes["note"] = " ".join(said)
    return "".join(parts), notes
