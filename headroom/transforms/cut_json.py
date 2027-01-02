"""Lossless folds for JSON that no longer parses.

Coding agents cut long tool output in the middle, so a big JSON result often
reaches us with its middle missing. A JSON parser refuses it, but its lines are
still JSON: a JSON string cannot contain a line break, so the indentation of a
line that is a whole member or bracket is never data. On a single line, the rows
before and after the cut are still whole, and go into the table whole JSON gets.
"""

from __future__ import annotations

import json
import re

from .lossless_compaction import rust_lossless_pass

_STRING = r'"(?:[^"\\\x00-\x1f]|\\.)*"'
_SCALAR = rf"(?:{_STRING}|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null)"
_LINE = re.compile(
    rf"(?P<key>{_STRING})?(?P<colon>[ \t]*:[ \t]*)?"
    rf"(?P<value>{_SCALAR}|\{{\}}|\[\]|[{{}}\[\]])?(?P<comma>,?)"
)
_START = re.compile(r"^[ \t]*([\[{])(?=[ \t\r\n]*[\[{\"])", re.M)
# A comment or a code fence: a file someone wrote, which an agent may edit.
_DOCUMENT = re.compile(r"^[ \t]*(?://|/\*|```)", re.M)
_DECODER = json.JSONDecoder()
_MIN_LINES = 20
# The agent's header, its notice and the two lines it cut through; little else.
_MAX_OTHER_LINES = 6


def _cut_json_start(content: str) -> int | None:
    """Where the JSON starts, or ``None`` when there is none or it is whole.

    An agent puts a few lines of its own first. Brackets further down belong to a
    page, a document or a program.
    """
    found = _START.search(content)
    if _DOCUMENT.search(content):
        return None
    if found is None or content.count("\n", 0, found.start(1)) > _MAX_OTHER_LINES:
        return None
    start = found.start(1)
    try:
        _DECODER.raw_decode(content, start)
    except (ValueError, RecursionError):
        return start
    return None


def minify_cut_json(content: str) -> str | None:
    """``content`` without indentation, or ``None`` when it is not cut pretty-printed JSON.

    Lines that are not JSON (the agent's own header, the truncation notice, the halves it left) keep
    their bytes and stay on lines of their own.
    """
    lines = content.split("\n")
    if len(lines) < _MIN_LINES or _cut_json_start(content) is None:
        return None
    out: list[str] = []
    other = 0
    started = False
    last = ""  # the JSON line before this one
    for line in lines:
        compact = _compact(line)
        if compact is not None and not started:
            # An agent may put its own notice first, but JSON opens with a bracket.
            # A list in a source file (`NAMES = [`) has its bracket on another kind of line.
            if compact not in ("{", "["):
                return None
            started = True
        if compact is None:
            other += bool(line.strip())
            if other > _MAX_OTHER_LINES:
                return None
            out += ["\n", line]
        elif last and (last[-1] in "{[,:" or compact[0] in "}]"):
            out.append(compact)
        else:
            out += ["\n", compact]
        last = compact or ""
    minified = "".join(out[1:])
    return minified if len(minified) < len(content) else None


def _compact(line: str) -> str | None:
    """The line without its padding when it is a JSON member, element or bracket."""
    match = _LINE.fullmatch(line.strip(" \t\r"))
    if match is None:
        return None
    key, colon, value = match["key"], match["colon"], match["value"]
    if (colon is None and key and value) or (colon and not (key and value)):
        return None
    if not (key or value):
        return None
    return f"{key or ''}{':' if colon else ''}{value or ''}{match['comma']}"


_MIN_ROWS = 5
_NEXT_ROW = re.compile(r"[ \t\r\n]*,[ \t\r\n]*(?=\{)")


def table_cut_json(content: str) -> str | None:
    """``content`` with each run of whole rows as a table, or ``None`` when that gains nothing.

    Everything around the rows, such as the halves at the cut, keeps its bytes.
    """
    start = _cut_json_start(content)
    if start is None:
        return None
    out: list[str] = []
    done, at = 0, start
    budget = 4 * len(content)  # an object that is cut is read again for every level inside it
    while budget > 0 and (at := content.find("{", at)) >= 0:
        end, rows = _whole_rows(content, at)
        budget -= max(end, at + 1) - at if rows else len(content) - at
        if rows < _MIN_ROWS:
            at += 1  # its members may hold a list
            continue
        run = content[at:end]
        table, step = rust_lossless_pass(f"[{run}]", "json_array")
        if step is not None and len(table) + 2 < len(run):
            out += [content[done:at], "\n", table.strip("\n"), "\n"]
            done = end
        at = end
    return "".join([*out, content[done:]]) if out else None


def _whole_rows(content: str, at: int) -> tuple[int, int]:
    """Where the comma-separated objects that start at ``at`` end, and how many there are."""
    end, rows = at, 0
    while True:
        try:
            _, end = _DECODER.raw_decode(content, at)
        except (ValueError, RecursionError):
            return end, rows
        rows += 1
        following = _NEXT_ROW.match(content, end)
        if following is None:
            return end, rows
        at = following.end()
