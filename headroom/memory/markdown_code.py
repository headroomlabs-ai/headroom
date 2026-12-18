"""Markdown line classification shared by the memory writers and sync adapters.

A memory file may quote Headroom's own markers (the managed block, the shared
index heading) as an example inside a code block. Recognising or editing those
markers must only consider lines outside fenced (``` or ~~~) and indented code
blocks, so the example is neither taken for Headroom's output nor rewritten.
"""

from __future__ import annotations


def markdown_lines(text: str) -> list[tuple[int, str, bool]]:
    """Each line of ``text`` as (start offset, line without its newline, inside a code block)."""
    out: list[tuple[int, str, bool]] = []
    fence: str | None = None
    in_indented = False
    previous_blank = True
    offset = 0
    for raw in text.splitlines(keepends=True):
        line = raw.rstrip("\r\n")
        start, offset = offset, offset + len(raw)
        stripped = line.strip()
        indent = _indent_columns(line)
        code_indent = indent >= 4
        if fence is not None:
            if indent < 4 and stripped.startswith(fence) and not stripped[len(fence) :].strip():
                fence = None
            out.append((start, line, True))
            continue
        if in_indented:
            if not stripped or code_indent:
                out.append((start, line, True))
                continue
            in_indented = False
        if indent < 4 and _is_fence_opener(stripped):
            marker = stripped[0]
            fence = stripped[: len(stripped) - len(stripped.lstrip(marker))]
            previous_blank = False
            out.append((start, line, True))
            continue
        if stripped and code_indent and previous_blank:
            in_indented = True
            out.append((start, line, True))
            continue
        out.append((start, line, False))
        previous_blank = not stripped
    return out


def _indent_columns(line: str) -> int:
    """Leading indentation in columns, a tab advancing to the next multiple of four (CommonMark)."""
    columns = 0
    for ch in line:
        if ch == " ":
            columns += 1
        elif ch == "\t":
            columns += 4 - columns % 4
        else:
            break
    return columns


def _is_fence_opener(stripped: str) -> bool:
    """A code fence opener: three or more backticks or tildes; a backtick fence's info string
    may not contain a backtick (so ```code``` on a line is inline code, not a fence)."""
    if stripped[:3] not in ("```", "~~~"):
        return False
    marker = stripped[0]
    info = stripped.lstrip(marker)
    return marker == "~" or "`" not in info
