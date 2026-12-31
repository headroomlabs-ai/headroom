"""Return just the matching lines, or a line range, of a retrieved original.

Opt-in with ``HEADROOM_CCR_SLICE=1``, which adds optional arguments to
``headroom_retrieve``. A call with only ``hash`` returns what it always has.

Line numbers count the original's ``\\n``-separated lines, from 1. A long line
(a compact JSON document) is shown as excerpts, addressed by character offset:
the whole JSON record around each match, or else the characters next to it.
``query`` is plain text matched without case, never a regular expression.
"""

from __future__ import annotations

import os
import re
from bisect import bisect_right
from collections.abc import Iterable, Iterator
from typing import Any

#: Most characters of original text one partial reply returns.
MAX_CHARS = 100_000
#: A longer line is shown as excerpts.
LONG_LINE_CHARS = 1000
#: Characters shown on each side of a match inside a long line, at least.
EXCERPT_CHARS = 300
#: The same, per context line asked for.
CHARS_PER_CONTEXT_LINE = 100
#: The largest JSON object or array shown whole around a match.
MAX_RECORD_CHARS = 4000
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


# A JSON string (or an unclosed one, to the end of the line), or a bracket.
_JSON_TOKEN = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*(?:"|\Z)|[{}\[\]]', re.DOTALL)


def _records(line: str) -> list[tuple[int, int]]:
    """The largest JSON objects and arrays of ``line`` that fit in a reply, in order.

    None of them overlap. An object that is a member's value starts at its key,
    so a match on the key finds it. Text that is not JSON just yields spans
    between brackets, which are as good a place to cut as any.
    """
    records: list[tuple[int, int]] = []
    opened: list[int] = []
    key: tuple[int, int] | None = None
    for token in _JSON_TOKEN.finditer(line):
        kind = line[token.start()]
        if kind == '"':
            key = token.span()
            continue
        if kind in "{[":
            named = key and line[key[1] : token.start()].strip() == ":"
            opened.append(key[0] if named and key else token.start())
        elif opened:
            start = opened.pop()
            if token.end() - start <= MAX_RECORD_CHARS:
                while records and records[-1][0] >= start:
                    records.pop()
                records.append((start, token.end()))
        key = None
    return records


def _excerpts(line: str, pattern: re.Pattern[str], width: int) -> list[tuple[int, int]]:
    """Spans of ``line`` around each match, overlapping ones merged.

    A match is shown with the JSON record that holds it, unless that is too
    large or so many match that whole records would crowd some out.
    """
    records = _records(line)
    starts = [start for start, _ in records]

    def around(match: re.Match[str]) -> tuple[int, int]:
        return max(match.start() - width, 0), min(match.end() + width, len(line))

    def whole(match: re.Match[str]) -> tuple[int, int]:
        start, end = around(match)
        i = bisect_right(starts, match.start()) - 1
        if i >= 0 and records[i][1] >= match.end():
            return min(start, records[i][0]), max(end, records[i][1])
        return start, end

    merged, fits = _merged(map(whole, pattern.finditer(line)))
    return merged if fits else _merged(map(around, pattern.finditer(line)))[0]


def _merged(spans: Iterable[tuple[int, int]]) -> tuple[list[tuple[int, int]], bool]:
    """Overlapping spans joined, and whether they fit in one reply.

    Stops once they do not, so a line with millions of matches costs no more
    memory than one reply.
    """
    merged: list[tuple[int, int]] = []
    total = 0
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            last_start, last_end = merged.pop()
            total -= last_end - last_start
            start, end = min(start, last_start), max(end, last_end)
        merged.append((start, end))
        total += end - start
        if total > MAX_CHARS:
            return merged, False
    return merged, True


def _labelled(i: int, start: int | None, text: str, length: int) -> str:
    """``text`` of line ``i``; ``start`` is its offset when it is only a part."""
    if start is None:
        return f"{i + 1}: {text}\n"
    return f"{i + 1} (chars {start + 1}-{start + len(text)} of {length}): {text}\n"


def _pieces(
    lines: list[str],
    wanted: list[int],
    matched: set[int],
    pattern: re.Pattern[str] | None,
    width: int,
) -> Iterator[tuple[int, int | None, str]]:
    """``(line index, offset in a line shown in part, text)`` of every piece."""
    for i in wanted:
        line = lines[i].rstrip("\r")
        if pattern is None or len(line) <= LONG_LINE_CHARS:  # a range asks for whole lines
            yield i, None, line
        elif i in matched:
            for start, end in _excerpts(line, pattern, width):
                yield i, start, line[start:end]
        else:
            yield i, 0, line[:width]


def slice_original(original: str, arguments: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The part of ``original`` the call asked for, and what was left out.

    Returns ``(content, notes)``. ``notes`` is empty when the call asked for
    no part and ``content`` is the whole original.
    """
    query = arguments.get("query")
    query = query if isinstance(query, str) and query else None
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
    width = EXCERPT_CHARS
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
        width = max(EXCERPT_CHARS, context * CHARS_PER_CONTEXT_LINE)
        wanted = []
        upto = 0
        for i in sorted(matched):
            if len(wanted) > MAX_CHARS // 4:  # more than any reply can hold
                break
            if i in in_range:
                upto_next = min(i + context + 1, in_range.stop)
                wanted.extend(range(max(i - context, upto, first), upto_next))
                upto = max(upto, upto_next)

    parts: list[str] = []
    used = 0
    shown: set[int] = set()
    stopped_at: int | None = None
    cut: set[int] = set()
    previous = -1
    context_dropped = False
    began = 0  # where the current line starts in ``parts``
    for i, offset, text in _pieces(lines, wanted, matched, pattern, width):
        if context_dropped and i not in matched:
            continue
        context_dropped = False
        length = len(lines[i].rstrip("\r"))
        piece = _labelled(i, offset, text, length)
        if previous >= 0 and i > previous + 1:
            piece = "...\n" + piece
        if i not in shown:
            began = len(parts)
        if used + len(piece) > MAX_CHARS and matched and not (shown & matched) - {i}:
            # The first match matters more than the lines before it.
            parts = parts[began:]
            used, shown, began = sum(map(len, parts)), shown & {i}, 0
            context_dropped = i not in matched
            if context_dropped:
                previous = -1
                continue
            piece = _labelled(i, offset, text, length)
        if used + len(piece) > MAX_CHARS:
            stopped_at = i
            if not parts:  # one piece larger than the limit
                room = MAX_CHARS - len(_labelled(i, length, "", length))
                parts.append(_labelled(i, offset or 0, text[:room], length))
                shown.add(i)
                cut.add(i)
            elif i in shown and began:  # the next reply starts with this whole line
                del parts[began:]
                shown.discard(i)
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
        if pattern is not None and stopped_at is None:
            said.append(
                f"For more around each match, raise context_lines (up to {MAX_CONTEXT_LINES})."
            )
    said.append("Call with only the hash for the whole original.")
    notes["note"] = " ".join(said)
    return "".join(parts), notes
