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
        indent = len(line) - len(line.lstrip(" "))
        code_indent = indent >= 4 or line.startswith("\t")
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
        if indent < 4 and stripped[:3] in ("```", "~~~"):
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


def code_line_starts(text: str) -> set[int]:
    """Start offsets of the lines of ``text`` that sit inside a code block."""
    return {start for start, _, in_code in markdown_lines(text) if in_code}


def line_start(text: str, index: int) -> int:
    """Start offset of the line holding ``text[index]``."""
    return text.rfind("\n", 0, index) + 1
