"""Close up the layout of well-known command output.

``ls -l``, ``ps aux``, ``df`` and ``pip list`` pad their columns, and ``git log``
spends four lines on the head of every commit. Every value stays; a commit id
keeps 12 of its 40 characters, which git accepts wherever it takes an id.

Output is recognised by its shape, because Codex does not say which command wrote
it. Each row must have the shape too, so text around the output keeps its bytes.
Tables whose cells can be blank (``docker ps``) are not here: a run of spaces may
be an empty cell.
"""

from __future__ import annotations

import re

# Each match covers the columns before the last, which may hold spaces of its own.
_LS_ROW = re.compile(
    r"[-dlbcpsD][-rwxsStTl]{9}[@+.]? +\d+ +\S+ +\S+ +\d+ +[A-Z][a-z]{2} +\d{1,2} +(?:\d\d:\d\d|\d{4}) "
)
_TABLES = (  # the heading and the rows under it
    (
        re.compile(r"USER +PID +%CPU +%MEM +VSZ +RSS +\S+ +STAT +START(?:ED)? +TIME +COMMAND"),
        re.compile(r"\S+ +\d+ +[\d.]+ +[\d.]+ +\d+ +\d+ +\S+ +\S+ +\S+ +[\d:.-]+ "),
    ),
    (
        re.compile(r"Filesystem +\S+ +Used +Avail\w* +\S+ .*Mounted on"),
        re.compile(r"\S+ +[\d.]+[A-Za-z]* +[\d.]+[A-Za-z]* +[\d.]+[A-Za-z]* +\d+% +"),
    ),
    (
        re.compile(r"Package +Version(?: +Editable project location)?"),
        re.compile(r"[A-Za-z0-9][\w.-]* +\d[\w.+!]* *(?=$|[/~]|[A-Z]:)"),
    ),
)
_COMMIT = re.compile(r"commit ([0-9a-f]{40})( \(.+\))?")
_MIN_ROWS = 3
_HEADER_LINES = 8  # an agent may put a few lines of its own first


def close_up_layout(content: str) -> str | None:
    """``content`` with its layout closed up, or ``None`` when there is none we know."""
    lines = content.split("\n")
    closed = _git_log(lines) or _listing(lines) or _table(lines)
    if closed is None:
        return None
    result = "\n".join(closed)
    return result if len(result) < len(content) else None


def _close(line: str, row: re.Pattern[str]) -> str:
    found = row.match(line)
    return re.sub(r" {2,}", " ", found[0]) + line[found.end() :] if found else line


def _listing(lines: list[str]) -> list[str] | None:
    rows = sum(_LS_ROW.match(line) is not None for line in lines)
    # A listing quoted in a document is a small part of it.
    if rows < _MIN_ROWS or 2 * rows < sum(bool(line.strip()) for line in lines):
        return None
    return [_close(line, _LS_ROW) for line in lines]


def _table(lines: list[str]) -> list[str] | None:
    for at, line in enumerate(lines[:_HEADER_LINES]):
        for heading, row in _TABLES:
            if heading.fullmatch(line.rstrip()):
                end = at + 1
                while end < len(lines) and lines[end].strip():
                    end += 1  # another command may have written what follows a blank line
                rows = [_close(each, row) for each in lines[at + 1 : end]]
                return [*lines[: at + 1], *rows, *lines[end:]]
    return None


def _git_log(lines: list[str]) -> list[str] | None:
    """``git log`` with the head of each commit on one line; the rest keeps its bytes."""
    if not any(_COMMIT.fullmatch(line) for line in lines[:_HEADER_LINES]):
        return None
    out: list[str] = []
    addresses: dict[str, str] = {}
    at = commits = 0
    while at < len(lines):
        commit = _COMMIT.fullmatch(lines[at])
        end = at + 1
        head: dict[str, str] = {}
        while commit and end < len(lines) and (field := re.match(r"(\w+): +(.+)", lines[end])):
            head[field[1]] = field[2]
            end += 1
        if commit is None or not {"Author", "Date"} <= head.keys() <= {"Merge", "Author", "Date"}:
            out.append(lines[at])
            at += 1
            continue
        commits += 1
        author = head["Author"]
        merge = f" merge {head['Merge']}" if "Merge" in head else ""
        # An address is worth saying once, unless the name has used another one since.
        name = author.partition(" <")[0]
        who = name if addresses.get(name) == author else author
        addresses[name] = author
        out.append(f"commit {commit[1][:12]}{commit[2] or ''}{merge} | {who} | {head['Date']}")
        at = end
        if at < len(lines) and not lines[at]:
            at += 1
    return out if commits else None
