"""Marker-delimited blocks that Headroom manages inside instruction files.

``headroom learn`` and the memory exporters rewrite a section of files the
model reads as instructions on every turn — ``CLAUDE.md``/``CLAUDE.local.md``,
``AGENTS.md``, ``GEMINI.md``, ``GROK.md``, ``.cursor/rules/*.mdc``. The section
is delimited by two HTML-comment markers and rebuilt from content derived from
session transcripts (tool output, error text, user messages, extracted
memories), which an attacker can influence.

Content containing our end marker used to terminate the block early: whatever
followed it landed outside, where the next run's non-greedy match never looked
again, leaving a persistent instruction in a file that is often committed and
team-shared. Any other HTML comment would hide text from the human reading the
file while the model still reads it.

:func:`sanitize_block_text` turns ``<!--`` / ``-->`` into ``&lt;!--`` /
``--&gt;``, so content can neither close our markers nor hide itself. It is
visible by design: a reviewer diffing the file sees that something tried to
open a comment.

:func:`block_pattern` matches from a start marker to the **nearest** end
marker. Because written content can no longer contain our end marker, that is
the whole block, and the match never runs past it into hand-written text that
happens to quote the marker later in the file. A file an earlier version
already split keeps its escaped tail outside the block: the tail no longer
grows, but it has to be removed by hand.
"""

from __future__ import annotations

import re

from markdown_it import MarkdownIt
from markdown_it.token import Token

# Block structure comes from a CommonMark parser, not from per-line guesses: whether a line
# opens, closes or sits inside a code fence depends on list items, blockquotes and lazy
# paragraph continuation, which only a full block parser reads correctly.
MARKDOWN = MarkdownIt("commonmark")
# The parser breaks lines at \r\n, \r and \n only (str.splitlines also breaks at \f, \x85 ...).
LINE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+$")


def sanitize_block_text(text: str) -> str:
    """Neutralise HTML comment delimiters so *text* cannot close our markers."""
    return text.replace("<!--", "&lt;!--").replace("-->", "--&gt;")


def block_pattern(start: str, end: str) -> re.Pattern[str]:
    """Pattern for the managed block: *start* marker to the nearest *end* marker."""
    return re.compile(re.escape(start) + r".*?" + re.escape(end), re.DOTALL)


def marker_lines(text: str) -> set[int]:
    """Indexes of the lines CommonMark reads as a top-level HTML block of exactly one line.

    Only such a line can be one of our markers: a marker quoted inside prose, inside a
    fenced or indented code block, or inside a longer HTML block is hand-written content.
    """
    return {
        token.map[0]
        for token in MARKDOWN.parse(text)
        if token.type == "html_block"
        and token.level == 0
        and token.map is not None
        and token.map[1] - token.map[0] == 1
    }


def find_managed_block(text: str, start_marker: str, end_marker: str) -> tuple[int, int] | None:
    """``(start, end)`` offsets of the managed block, or None.

    The block is a line that is exactly the start marker through the next line that is
    exactly the end marker, each a one-line top-level HTML block (see :func:`marker_lines`).
    A span that holds another start marker line inside code is not one block: a body left
    with an open fence swallows the next block's start, so it is skipped, never replaced.
    ``end`` stops after the end marker, before its line break.
    """
    lines = LINE.findall(text)
    visible = marker_lines(text)
    offset = 0
    start: int | None = None
    nested = False  # a start marker line inside code since the pending start
    for index, line in enumerate(lines):
        bare = line.rstrip()
        if index in visible:
            if bare == start_marker:
                start, nested = offset, False
            elif bare == end_marker and start is not None:
                if not nested:
                    return start, offset + len(bare)
                start, nested = None, False
        elif bare == start_marker:
            nested = True
        offset += len(line)
    return None


def level2_headings(text: str) -> list[tuple[int, str]]:
    """``(line index, title)`` of each top-level ``##`` heading CommonMark reads in *text*."""
    tokens = MARKDOWN.parse(text)
    return [
        (token.map[0], tokens[i + 1].content.strip())
        for i, token in enumerate(tokens)
        if token.type == "heading_open"
        and token.tag == "h2"
        and token.level == 0
        and token.map is not None
    ]


def unclosed_fence(text: str) -> Token | None:
    """Return the code fence that *text* ends inside without a closing line, or None."""
    source = text + "\n"
    lines = len(LINE.findall(source))
    # With a final line break every content line of a fence ends with one, so a fence
    # without a closer holds one content line more than a closed fence of the same span.
    for token in MARKDOWN.parse(source):
        if (
            token.type == "fence"
            and token.map is not None
            and token.map[1] == lines
            and token.content.count("\n") == token.map[1] - token.map[0] - 1
        ):
            return token
    return None


def block_shape(text: str) -> list[tuple[str, int | None, str]]:
    return [
        (t.type, t.map[0] if t.map else None, t.content if t.type == "fence" else "")
        for t in MARKDOWN.parse(text + "\n")
    ]


def close_open_fence(text: str, after_paragraph: bool = False) -> str:
    """Append the closing fence if *text* ends inside an unclosed code fence.

    Recommendation bodies are transcript-derived. An unclosed fence would keep
    ``find_managed_block`` inside a code block up to the end marker, so the
    block would not be found and every apply would append another one.
    ``after_paragraph`` says the line before *text* in the file is paragraph text,
    which decides whether a line such as ``2. ```sh`` continues it or starts a list.

    The closer repeats the opener's fence run behind the container prefix of the
    opener's line (list markers become spaces, ``>`` stays), and is kept only if the
    parser then reads it as that fence's closing line and nothing else changes. When
    it does not, the text is returned unchanged: a fence that ends inside a list item
    or a blockquote is also ended by the next unindented line, so nothing is swallowed.
    """
    lead = "x\n" if after_paragraph else "# x\n"
    fence = unclosed_fence(lead + text)
    if fence is None or fence.map is None:
        return text
    opener = re.split(r"\r\n|\r|\n", lead + text)[fence.map[0]]
    prefix = opener[: opener.index(fence.markup)]
    closer = "".join(c if c in " \t>" else " " for c in prefix) + fence.markup
    closed = f"{text}\n{closer}"
    if unclosed_fence(lead + closed) is None and block_shape(lead + closed) == block_shape(
        lead + text
    ):
        return closed
    return text


__all__ = [
    "LINE",
    "MARKDOWN",
    "block_pattern",
    "block_shape",
    "close_open_fence",
    "find_managed_block",
    "level2_headings",
    "marker_lines",
    "sanitize_block_text",
    "unclosed_fence",
]
