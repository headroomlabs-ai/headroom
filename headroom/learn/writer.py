"""Context writers — write learned patterns to agent-specific context files.

Writers take Recommendations and write them to the appropriate context
injection mechanism for each agent system (CLAUDE.md, .cursorrules, etc.).
"""

from __future__ import annotations

import html
import os
import re
import subprocess
from abc import ABC, abstractmethod
from dataclasses import replace
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

from markdown_it import MarkdownIt
from markdown_it.token import Token

from headroom._subprocess import run
from headroom.binaries import which_outside_cwd

from .. import fsutil
from ..managed_block import sanitize_block_text
from ._shared import claude_config_dir
from .models import (
    ProjectInfo,
    Recommendation,
    RecommendationTarget,
)

# Marker delimiters for Headroom-managed sections. Everything written between
# them goes through sanitize_block_text() first, so transcript-derived content
# cannot close the block early (see headroom.managed_block).
_MARKER_START = "<!-- headroom:learn:start -->"
_MARKER_END = "<!-- headroom:learn:end -->"


# Block structure comes from a CommonMark parser, not from per-line guesses: whether a line
# opens, closes or sits inside a code fence depends on list items, blockquotes and lazy
# paragraph continuation, which only a full block parser reads correctly.
_MARKDOWN = MarkdownIt("commonmark")
# The parser breaks lines at \r\n, \r and \n only (str.splitlines also breaks at \f, \x85 ...).
_LINE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+$")


def _unclosed_fence(text: str) -> Token | None:
    """Return the code fence that *text* ends inside without a closing line, or None."""
    source = text + "\n"
    lines = len(_LINE.findall(source))
    # With a final line break every content line of a fence ends with one, so a fence
    # without a closer holds one content line more than a closed fence of the same span.
    for token in _MARKDOWN.parse(source):
        if (
            token.type == "fence"
            and token.map is not None
            and token.map[1] == lines
            and token.content.count("\n") == token.map[1] - token.map[0] - 1
        ):
            return token
    return None


def _block_shape(text: str) -> list[tuple[str, int | None, str]]:
    return [
        (t.type, t.map[0] if t.map else None, t.content if t.type == "fence" else "")
        for t in _MARKDOWN.parse(text + "\n")
    ]


def _close_open_fence(text: str, after_paragraph: bool = False) -> str:
    """Append the closing fence if *text* ends inside an unclosed code fence.

    Recommendation bodies are transcript-derived. An unclosed fence would keep
    ``_find_managed_block`` inside a code block up to the end marker, so the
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
    fence = _unclosed_fence(lead + text)
    if fence is None or fence.map is None:
        return text
    opener = re.split(r"\r\n|\r|\n", lead + text)[fence.map[0]]
    prefix = opener[: opener.index(fence.markup)]
    closer = "".join(c if c in " \t>" else " " for c in prefix) + fence.markup
    closed = f"{text}\n{closer}"
    if _unclosed_fence(lead + closed) is None and _block_shape(lead + closed) == _block_shape(
        lead + text
    ):
        return closed
    return text


def _needs_gap(body: str) -> bool:
    """True if *body* must be kept apart from the savings line above it by a blank line.

    The savings line is paragraph text. A body that starts with a block a paragraph
    absorbs (``2.`` list item, ``---``, an HTML block that cannot interrupt a
    paragraph) would render differently below it than below its heading. A body that
    starts with paragraph text continues the savings line as it always has, unless
    a link reference definition starts it.
    """
    alone = _block_shape("# x\n" + body)
    below = _block_shape("x\n" + body)
    # the first three tokens are the lead line's open, inline and close tokens
    if len(alone) > 3 and alone[3][0] != "paragraph_open" and alone[3:] != below[3:]:
        return True
    # A link reference definition cannot interrupt a paragraph: right below the
    # savings line it would become its text, and links using it would break.
    return _references("# x\n" + body) != _references("x\n" + body)


def _references(text: str) -> object:
    """The link reference definitions *text* makes, by label."""
    env: dict[str, object] = {}
    _MARKDOWN.parse(text + "\n", env)
    return env.get("references")


def _after_paragraph(body: str, annotated: bool) -> bool:
    """True if the writer puts *body* right below paragraph text (the savings line)."""
    return annotated and not _needs_gap(body)


# An empty HTML block renders nothing visible and, after a blank line, ends any list or
# paragraph, so the next body starts afresh. It defines no link reference label, so it
# cannot redefine one the file already uses, and sanitize_block_text leaves it as is.
_BODY_SEPARATOR = "<div></div>"


def _body_lines(body: str, annotated: bool) -> list[str]:
    """Lines ``_build_section`` writes below a heading for *body*."""
    safe = sanitize_block_text(body)
    closed = _close_open_fence(safe, _after_paragraph(safe, annotated))
    lines = []
    if annotated:
        lines.append("*~1 tokens/session saved*")
        if _needs_gap(closed):
            lines.append("")
    return [*lines, closed]


def _render_body(body: str, annotated: bool) -> str:
    """HTML of *body* written under a heading, as ``_build_section`` writes it."""
    html: str = _MARKDOWN.render("\n".join(["### x", *_body_lines(body, annotated), ""]))
    return html


def _defines_reference(body: str) -> bool:
    """True if *body* holds a link reference definition (fenced code aside)."""
    return bool(_references(sanitize_block_text(body)))


def join_bodies(first: str, second: str, annotated: bool = False) -> str | None:
    """Join two bodies written under one heading so each renders as it does alone.

    The joined body must render, below the heading and the savings line when
    ``annotated``, as *first* below them followed by *second* below a heading of its
    own: no list, paragraph or HTML block runs from one into the other. *first* has
    its open code fence closed. When a blank line alone is not enough (two lists would
    become one, an ordered list would renumber), an empty HTML block goes between
    them. Returns None when neither keeps both bodies as they are (raw HTML such as
    ``<pre>`` left open): they then stay apart.

    A body that defines a link reference is never joined: the first definition of a
    label wins across the whole file, and the merged section's new place in the
    savings order could change which one that is for links in other sections.
    """
    if _defines_reference(first) or _defines_reference(second):
        return None
    above = _render_body(first, annotated)
    below = _render_body(second, False)[len(_MARKDOWN.render("### x\n")) :]
    safe = sanitize_block_text(first)
    closing = _close_open_fence(safe, _after_paragraph(safe, annotated))[len(safe) :]
    for gap, between in (("\n\n", ""), (f"\n\n{_BODY_SEPARATOR}\n\n", f"{_BODY_SEPARATOR}\n")):
        joined = f"{first}{closing}{gap}{second}"
        if _render_body(joined, annotated) == above + between + below:
            return joined
    return None


def _find_managed_block(text: str) -> tuple[int, int] | None:
    """Return the ``(start, end)`` offsets of the managed block, or None.

    The block is a line that is exactly the start marker through the next line
    that is exactly the end marker -- the shape ``_build_section`` writes. A
    marker counts only where the CommonMark parser reads its line as a top-level
    HTML block of that one line: a marker quoted inside prose (sharing its line
    with other text, or indented), inside a fenced or indented code block (a
    Markdown example) or inside a longer HTML block such as <textarea>, <pre> or
    <div> is not a block boundary, and a start marker with no end marker before the next
    start marker is not a block. Every reader and writer of the block in
    this module uses this one span, so the block that is parsed is the block
    that is replaced (#4339). ``end`` stops after the end marker, before its
    line break.

    A span that holds another start marker line inside code is not one block of
    ours: a body left with an open fence swallows the next block's start, and that
    block's own fence line would then close it. It is skipped, never replaced, so
    the text between the two blocks is never overwritten.

    A block that an older version wrote with raw HTML left open (``<pre>`` with no
    ``</pre>``) hides its own end marker and is not found: where it ends cannot be
    known, so ``_merge_into_file`` leaves such a file unchanged instead of guessing.
    """
    tokens = _MARKDOWN.parse(text)
    lines = _LINE.findall(text)
    visible: set[int] = set()
    for token in tokens:
        # A comment block ends on its own line, so a marker is a one-line block. A marker
        # line inside a longer block (<textarea>, <pre>, <div> ...) is hand-written content.
        if (
            token.type == "html_block"
            and token.level == 0
            and token.map is not None
            and token.map[1] - token.map[0] == 1
        ):
            visible.add(token.map[0])
    offset = 0
    start: int | None = None
    nested = False  # a start marker line inside code since the pending start
    for index, line in enumerate(lines):
        bare = line.rstrip()
        if index in visible:
            if bare == _MARKER_START:
                start, nested = offset, False
            elif bare == _MARKER_END and start is not None:
                if not nested:
                    return start, offset + len(bare)
                start, nested = None, False
        elif bare == _MARKER_START:
            nested = True
        offset += len(line)
    return None


def _has_marker_line(text: str) -> bool:
    """True if a line of *text* is exactly a start or end marker, wherever it sits."""
    return any(line.rstrip() in (_MARKER_START, _MARKER_END) for line in _LINE.findall(text))


def _read_text_tolerant(file_path: Path) -> str:
    """Read an existing context file that we are about to rewrite as UTF-8.

    These files are predominantly valid UTF-8 but may carry a stray legacy
    byte (e.g. a cp1252 em-dash ``0x97``). Strict UTF-8 decoding aborts the
    whole ``--apply`` on a single such byte, so fall back to UTF-8 with
    replacement: this preserves the valid UTF-8 content — a full-file cp1252
    fallback would instead turn every genuine UTF-8 em-dash into mojibake —
    and the subsequent ``write_text(encoding="utf-8")`` self-heals the file.
    """
    raw = file_path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("utf-8", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


# =============================================================================
# Abstract Writer
# =============================================================================


class ContextWriter(ABC):
    """Base class for writing recommendations to context/memory files."""

    @abstractmethod
    def write(
        self,
        recommendations: list[Recommendation],
        project: ProjectInfo,
        dry_run: bool = True,
    ) -> WriteResult: ...


# =============================================================================
# Write Result
# =============================================================================


class WriteResult:
    """Result of a write operation."""

    def __init__(self) -> None:
        self.files_written: list[Path] = []
        self.content_by_file: dict[Path, str] = {}
        self.dry_run: bool = True
        # Human-readable notices (e.g. legacy CLAUDE.md migration) surfaced by the CLI.
        self.warnings: list[str] = []

    def add(self, path: Path, content: str) -> None:
        self.files_written.append(path)
        self.content_by_file[path] = content


# =============================================================================
# Shared section builder
# =============================================================================


def _build_section(recommendations: list[Recommendation]) -> str:
    """Build the marker-delimited section content from recommendations.

    A body that leaves raw HTML open (``<pre>``, ``<script>`` ... with no closing tag)
    swallows the end marker, and the block could never be found again; one closed by a
    later body's tag swallows the headings between them. An HTML block holding the end
    marker or a heading is closed at the end of the body that opens it (``</pre>`` ...),
    so every line it held, a literal ``### `` line included, stays that body's text.
    A block with no closing tag has its opening ``<`` written as ``&lt;`` instead, and
    the code fence that can expose is balanced inside the body, so a later heading
    never becomes code.
    A section that still is not found whole is returned unchanged, and
    ``_merge_into_file`` refuses to write it.
    """
    # Section names and bodies come from transcript-derived analysis (tool
    # output, error text, user messages): they must not close our markers.
    # The annotation line before a body is paragraph text; the heading is not.
    safe = [sanitize_block_text(r.content) for r in recommendations]
    bodies = [
        _close_open_fence(body, _after_paragraph(body, r.estimated_tokens_saved > 0))
        for r, body in zip(recommendations, safe)
    ]
    section, rows, heads = _render_section(recommendations, bodies)
    for _ in range(section.count("\n")):
        last = len(_LINE.findall(section)) - 1  # the end marker line
        # Raw HTML a body leaves open hides every line up to a closing tag, which a
        # later body can supply: then the end marker shows but a heading does not.
        covered = [*heads, last]
        opener = next(
            (
                token.map[0]
                for token in _MARKDOWN.parse(section)
                if token.type == "html_block"
                and token.level == 0
                and token.map is not None
                and 0 < token.map[0]
                and any(token.map[0] <= line < token.map[1] for line in covered)
            ),
            None,
        )
        if opener is None:
            break
        # the body whose lines hold the opener: the last one that starts at or before it
        index = next((i for i in reversed(range(len(rows))) if rows[i] <= opener), None)
        if index is None:
            break
        parts = re.split(r"(\r\n|\r|\n)", bodies[index])
        line = 2 * (opener - rows[index])
        if line >= len(parts):
            break
        closer = _html_block_closer("".join(parts[line:]))
        if closer is not None and not bodies[index].endswith(f"\n{closer}"):
            # Close the block at the end of its own body: every line it held, a literal
            # "### " line included, stays that body's text.
            bodies[index] = f"{bodies[index]}\n{closer}"
        else:
            # An HTML block starts with "<" after at most three spaces: that is its opener.
            parts[line] = parts[line].replace("<", "&lt;", 1)
            escaped = "".join(parts)
            after = _after_paragraph(escaped, recommendations[index].estimated_tokens_saved > 0)
            bodies[index] = _escape_headings(_close_open_fence(escaped, after), after, line // 2)
        section, rows, heads = _render_section(recommendations, bodies)
    return section


# CommonMark HTML blocks that run past blank lines, and the text that ends each one
# (comments cannot occur: sanitize_block_text escapes them).
_HTML_TAG_BLOCK = re.compile(r" {0,3}<(pre|script|style|textarea)(?=[ \t>\r\n]|$)", re.IGNORECASE)
_HTML_BLOCK_CLOSERS = (
    (re.compile(r" {0,3}<\?"), "?>"),
    (re.compile(r" {0,3}<!\[CDATA\["), "]]>"),
    (re.compile(r" {0,3}<![A-Za-z]"), ">"),
)


class _EndTags(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.ends: list[str] = []

    def handle_endtag(self, tag: str) -> None:
        self.ends.append(tag)


def _html_block_closer(block: str) -> str | None:
    """The line that ends the raw HTML block *block* starts, or None if none does.

    A closing tag counts only if an HTML reader also sees it close the block: after
    an unfinished attribute such as ``<pre class="x`` it would read the closer, and
    every rule after it, as attribute text."""
    match = _HTML_TAG_BLOCK.match(block)
    if match:
        closer = f"</{match.group(1).lower()}>"
        reader = _EndTags()
        reader.feed(f"{block}\n{closer}")
        reader.close()
        return closer if reader.ends[-1:] == [match.group(1).lower()] else None
    return next((closer for pattern, closer in _HTML_BLOCK_CLOSERS if pattern.match(block)), None)


def _escape_headings(body: str, after_paragraph: bool, start: int) -> str:
    """Write each line from line *start* of *body* that would start a saved rule as
    ``\\### ``: CommonMark shows it as the same literal text, and it stays in this
    body instead of splitting off as a rule of its own."""
    lead = "x\n" if after_paragraph else "# x\n"
    parts = re.split(r"(\r\n|\r|\n)", body)
    for token in _MARKDOWN.parse(lead + body):
        if token.type == "heading_open" and token.level == 0 and token.map is not None:
            line = 2 * (token.map[0] - 1)
            if line >= 2 * start and parts[line].startswith("### "):
                parts[line] = "\\" + parts[line]
    return "".join(parts)


def _one_line(section: str) -> str:
    """A heading is one line: a title the model split across lines would leave its
    continuation outside the heading, where it can open raw HTML or code. Only the
    line breaks are joined: spaces inside the title (a command in a code span) stay,
    so two different titles never become the same section."""
    return re.sub(r"[ \t]*(?:\r\n|\r|\n)[ \t]*", " ", section.strip())


def _render_section(
    recommendations: list[Recommendation], bodies: list[str]
) -> tuple[str, list[int], list[int]]:
    """Render the section; also return the line number each body and each heading
    starts on."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    lines = [
        _MARKER_START,
        "## Headroom Learned Patterns",
        f"*Auto-generated by `headroom learn` on {now} — do not edit manually*",
        "",
    ]
    rows: list[int] = []
    heads: list[int] = []
    for rec, body in zip(recommendations, bodies):
        heads.append(sum(len(re.split(r"\r\n|\r|\n", line)) for line in lines))
        lines.append(f"### {sanitize_block_text(_one_line(rec.section))}")
        if rec.estimated_tokens_saved > 0:
            lines.append(f"*~{rec.estimated_tokens_saved:,} tokens/session saved*")
            if _needs_gap(body):
                lines.append("")
        rows.append(sum(len(re.split(r"\r\n|\r|\n", line)) for line in lines))
        lines.append(body)
        lines.append("")

    lines.append(_MARKER_END)
    return "\n".join(lines), rows, heads


# Matches the "*~N tokens/session saved*" annotation emitted by _build_section.
_TOKENS_ANNOTATION_PATTERN = re.compile(r"\*~([\d,]+) tokens/session saved\*\n?")
# New recommendations contain raw annotations; saved blocks contain the
# escaped delimiters emitted by sanitize_block_text. Recognize both without
# unescaping transcript-derived content or weakening managed-block boundaries.
_PATTERN_ID_PATTERN = re.compile(
    r"(?:<!--|&lt;!--)\s*headroom:pattern-id:([^\s>]+)\s*(?:-->|--&gt;)\s*$"
)


def _tagged_pattern_id(line: str) -> str | None:
    """Return the id inside a bullet's pattern-id comment, if any.

    ``_build_section`` sanitizes block content, so on disk the comment reads
    ``&lt;!-- ... --&gt;``; match against the decoded line so carried-forward
    sections are still recognized as lifecycle-tracked. Callers keep the
    original (still-sanitized) line when the bullet survives.
    """
    match = _PATTERN_ID_PATTERN.search(html.unescape(line))
    return match.group(1) if match else None


def _merge_markdown_items(
    new_content: str,
    prior_content: str,
    active_item_ids: frozenset[str] | None = None,
) -> str | None:
    """Merge simple markdown bullets, preferring new text for stable IDs.

    ``active_item_ids`` is the producing learner's authoritative set of ids
    that are still alive — it must include the items that this batch omitted
    only because of ranking or top-N capping, otherwise still-active advice
    is deleted. When it is supplied, a prior item is carried forward only
    while its `headroom:pattern-id` is in the set, so an expired or
    tombstoned item is genuinely removed instead of being pinned forever.
    Prior items with no id predate id tagging: a still-active one is
    re-emitted by the current run with an id and collapses into that line by
    visible text, so dropping the untagged leftovers removes only items the
    learner no longer considers active.

    Passing ``None`` means the producer exposes no lifecycle signal, and the
    merge degrades to a plain union of new and prior items.
    """

    def _items(content: str) -> list[tuple[str | None, str, str]] | None:
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        if any(not line.startswith("- ") for line in lines):
            return None
        items: list[tuple[str | None, str, str]] = []
        for line in lines:
            pattern_id = _tagged_pattern_id(line)
            visible = _PATTERN_ID_PATTERN.sub("", line).strip().casefold()
            items.append((pattern_id, visible, line))
        return items

    new_items = _items(new_content)
    prior_items = _items(prior_content)
    if new_items is None or prior_items is None:
        return None

    if active_item_ids is not None:
        prior_items = [
            item for item in prior_items if item[0] is not None and item[0] in active_item_ids
        ]

    merged: list[str] = []
    seen_ids: set[str] = set()
    seen_content: set[str] = set()
    for pattern_id, visible, line in (*new_items, *prior_items):
        if (pattern_id is not None and pattern_id in seen_ids) or visible in seen_content:
            continue
        if pattern_id is not None:
            seen_ids.add(pattern_id)
        seen_content.add(visible)
        merged.append(line)
    return "\n".join(merged)


def _authoritative_item_ids(
    recommendations: list[Recommendation],
) -> frozenset[str] | None:
    """Union every lifecycle signal the current run carries, or None.

    A section the new run did not re-emit cannot be judged by its own
    recommendation — that recommendation is exactly what is missing. The
    sets the run *does* carry stand in for it: a producer publishes one set
    per run covering all of its live items, so an id absent from every set
    in the run is one no producer still claims. Returns ``None`` when no
    recommendation carries a signal, which keeps the historical
    carry-everything behaviour for runs that cannot speak to lifecycle.
    """
    signals = [r.active_item_ids for r in recommendations if r.active_item_ids is not None]
    if not signals:
        return None
    return frozenset().union(*signals)


def _prune_carried_section(
    content: str,
    active_item_ids: frozenset[str],
) -> str | None:
    """Drop expired id-tagged bullets from a section the new run did not re-emit.

    This is the deletion path for a heading whose last item expired: the
    producer stops emitting the section entirely, so the same-section merge
    never runs and the heading would otherwise be carried forward forever.

    Only bullets carrying a `headroom:pattern-id` are removable — they come
    from a lifecycle-tracked producer, so their absence from
    ``active_item_ids`` means that producer dropped them. Untagged bullets
    are kept: unlike the same-section merge, where a still-active legacy
    item is re-emitted with an id by the same run and collapses by visible
    text, nothing in this path would bring an untagged bullet back, so
    deleting it would discard content on no evidence.

    Returns the pruned content, or ``None`` when the section carries no
    tagged bullets at all and is therefore not a tracked section to prune.
    """
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if not lines or any(not line.startswith("- ") for line in lines):
        return None
    kept: list[str] = []
    saw_tracked_item = False
    for line in lines:
        pattern_id = _tagged_pattern_id(line)
        if pattern_id is None:
            kept.append(line)
            continue
        saw_tracked_item = True
        if pattern_id in active_item_ids:
            kept.append(line)
    if not saw_tracked_item:
        return None
    return "\n".join(kept)


def extract_marker_block(file_content: str) -> str | None:
    """Return the raw text of the headroom:learn marker block, or None.

    Unlike _parse_prior_recommendations, this returns the block verbatim
    (including the start/end markers) so it can be fed back to an LLM as
    context without losing formatting. Returns None if no block is present.
    """
    span = _find_managed_block(file_content)
    return file_content[span[0] : span[1]] if span else None


def _parse_prior_recommendations(existing: str) -> list[Recommendation]:
    """Parse recommendations out of a prior marker block.

    Returns [] if no marker block is present or it contains no sections.
    The returned Recommendation objects are round-trip compatible with
    _build_section — target is set to a placeholder since the marker block
    itself doesn't record it (blocks are always per-file and per-target).
    """
    span = _find_managed_block(existing)
    if not span:
        return []
    inner = existing[span[0] + len(_MARKER_START) : span[1] - len(_MARKER_END)]

    lines = _LINE.findall(inner)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    # A recommendation starts only at a top-level "### " heading, as _build_section writes
    # it; the same line inside a fence, an HTML block, a blockquote or a list item is body.
    starts = [
        token.map[0]
        for token in _MARKDOWN.parse(inner)
        if token.type == "heading_open"
        and token.tag == "h3"
        and token.level == 0
        and token.map is not None
        and lines[token.map[0]].startswith("### ")
    ]

    recs: list[Recommendation] = []
    for index, start in enumerate(starts):
        end = offsets[starts[index + 1]] if index + 1 < len(starts) else len(inner)
        heading_line, _, body = inner[offsets[start] + len("### ") : end].partition("\n")
        heading = heading_line.strip()
        if not heading:
            continue

        tokens_saved = 0
        tokens_match = _TOKENS_ANNOTATION_PATTERN.match(body)
        if tokens_match:
            tokens_saved = int(tokens_match.group(1).replace(",", ""))
            body = body[tokens_match.end() :]

        recs.append(
            Recommendation(
                target=RecommendationTarget.CONTEXT_FILE,
                section=heading,
                content=body.rstrip(),
                estimated_tokens_saved=tokens_saved,
            )
        )
    return recs


def _merge_recommendations(
    file_path: Path,
    new_recommendations: list[Recommendation],
) -> list[Recommendation]:
    """Union new recommendations with prior ones whose section is not re-surfaced.

    Sections produced by the current run take precedence over same-named
    prior sections — the latest analysis is authoritative. Prior sections
    whose headings do not reappear in the new run are carried forward so
    a re-run doesn't silently drop accumulated learnings. To fully rebuild
    the block, delete it manually and re-run.

    Recommendations that opt into ``preserve_prior_items`` are merged at the
    item level instead, bounded by their ``active_item_ids`` lifecycle signal
    so prior items can still expire out of the file.

    That signal also reaches the carried-forward sections. A category whose
    last item expires stops producing a recommendation at all, so its
    heading never enters the same-section merge; without pruning the carry
    path too, those bullets would be pinned in the file forever. Sections
    holding no id-tagged items are carried untouched, as before.
    """
    if not file_path.exists():
        return new_recommendations
    prior = _parse_prior_recommendations(_read_text_tolerant(file_path))
    if not prior:
        return new_recommendations
    prior_by_section = {_one_line(r.section): r for r in prior}
    merged_new: list[Recommendation] = []
    for recommendation in new_recommendations:
        prior_recommendation = prior_by_section.get(_one_line(recommendation.section))
        if recommendation.preserve_prior_items and prior_recommendation is not None:
            merged_content = _merge_markdown_items(
                recommendation.content,
                prior_recommendation.content,
                recommendation.active_item_ids,
            )
            if merged_content is not None:
                recommendation = replace(recommendation, content=merged_content)
        merged_new.append(recommendation)

    new_sections = {_one_line(r.section) for r in merged_new}
    run_active_item_ids = _authoritative_item_ids(merged_new)
    carried: list[Recommendation] = []
    for prior_recommendation in prior:
        if _one_line(prior_recommendation.section) in new_sections:
            continue
        if run_active_item_ids is not None:
            pruned = _prune_carried_section(prior_recommendation.content, run_active_item_ids)
            if pruned is not None:
                if not pruned:
                    # Every tracked item under this heading is gone; the
                    # heading goes with them rather than outliving them.
                    continue
                prior_recommendation = replace(prior_recommendation, content=pruned)
        carried.append(prior_recommendation)
    return merged_new + carried


class _HiddenBlockError(Exception):
    """The managed block would be written where the parser cannot find it again."""


def _merge_into_file(file_path: Path, new_recommendations: list[Recommendation]) -> str:
    """Merge new recommendations with any existing marker block and rebuild the file.

    Raises ``_HiddenBlockError`` instead of returning a file whose block the next
    apply could not find (it would append another hidden copy every time), and
    instead of touching a file whose own block cannot be found for certain.
    """
    merged = _merge_recommendations(file_path, new_recommendations)
    section = _build_section(merged)
    head, tail = "", "\n"
    if file_path.exists():
        existing = _read_text_tolerant(file_path)
        # Replace only the managed block itself; marker strings quoted in
        # prose on either side are hand-written text (#4339).
        span = _find_managed_block(existing)
        if span:
            head, tail = existing[: span[0]], existing[span[1] :]
        elif _has_marker_line(existing):
            # A marker line but no whole block: an older block may be hidden here
            # (start without a visible end, or a marker inside raw HTML or code).
            # Neither guessing its end nor appending a second block is safe.
            raise _HiddenBlockError(
                f"Left {file_path} unchanged: it has a Headroom learnings marker line "
                f"but no complete learnings block (a start marker without its end marker, "
                f"or a marker inside raw HTML or a code fence, such as <pre> without "
                f"</pre>). Remove the stray marker, or close the HTML or fence, then run again."
            )
        else:
            head = existing.rstrip() + "\n\n"
    if _find_managed_block(head + section + tail) != (len(head), len(head) + len(section)):
        raise _HiddenBlockError(
            f"Left {file_path} unchanged: raw HTML or a code fence in it that is never "
            f"closed (such as <pre> without </pre>, or ``` without its closing fence) "
            f"hides the Headroom learnings block, so it can be neither found nor replaced "
            f"safely. Close or remove it, then run again."
        )
    return head + section + tail


def _project_write_root(path: Path, project_root: Path) -> Path | None:
    """Return *project_root* when *path* is a project-controlled target.

    Repository-controlled instruction files live inside the project and must
    neither follow a committed symlink nor resolve outside the project root.
    User-global targets (``~/.claude/projects/.../MEMORY.md``,
    ``~/.codex/instructions.md``) and the home directory acting as a project
    keep the existing dotfile-symlink behavior.
    """
    root = Path(os.path.abspath(project_root))
    if fsutil.is_home_path(root):
        return None
    try:
        Path(os.path.abspath(path)).relative_to(root)
    except ValueError:
        return None
    return project_root


def _write_block(
    result: WriteResult,
    path: Path,
    recommendations: list[Recommendation],
    dry_run: bool,
    *,
    root: Path | None = None,
) -> bool:
    """Merge *recommendations* into *path*; a block that would be hidden becomes a warning.

    Returns False when *path* was left unchanged for that reason. When *root* is
    given, *path* is project-controlled: a symlinked target or parent, or a
    target escaping *root*, is refused before the file is read or written.
    """
    if root is not None:
        path = fsutil.confined_path(path, root=root)
    try:
        content = _merge_into_file(path, recommendations)
    except _HiddenBlockError as error:
        result.warnings.append(str(error))
        return False
    result.add(path, content)
    if not dry_run:
        if root is not None:
            fsutil.makedirs_confined(path.parent, root=root)
            fsutil.write_text(path, content, follow_symlinks=False, root=root)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            fsutil.write_text(path, content)
    return True


def _strip_marker_block(content: str) -> str:
    """Remove the headroom:learn marker block from text, tidying blank lines.

    Used when migrating a stale block out of the team-shared CLAUDE.md into the
    personal CLAUDE.local.md. Returns "" if nothing but the block remained.
    """
    cleaned = content
    while span := _find_managed_block(cleaned):
        cleaned = cleaned[: span[0]] + cleaned[span[1] :]
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned + "\n" if cleaned else ""


def _git(repo: Path, *argv: str) -> subprocess.CompletedProcess | None:
    """Run a git command in ``repo``; None when git is absent or hangs."""
    git_bin = which_outside_cwd("git")
    if git_bin is None:
        return None
    try:
        return run(
            [str(git_bin), *argv],
            capture_output=True,
            text=True,
            cwd=repo,
            timeout=5,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return None


def _ensure_git_ignored(target_path: Path, dry_run: bool) -> str | None:
    """Keep a personal context file out of git via ``.git/info/exclude``.

    ``CLAUDE.local.md`` is only personal if git actually ignores it, and nothing
    makes that true by default: git ships no rule for the name and neither does
    Claude Code, so the file lands in the next ``git add -A`` and the machine-
    specific absolute paths inside it reach teammates anyway -- the exact
    outcome issue #1072 set out to prevent.

    Writes to the per-clone exclude file rather than the repo's ``.gitignore``
    because the latter is team-shared and committed: appending to it would leave
    an unexpected diff in someone else's repo, trading one kind of pollution for
    another. Returns a warning instead of acting when the file is already
    tracked -- git honors no ignore rule for tracked files, so only
    ``git rm --cached`` can fix that, and running it here would silently stage a
    deletion in the user's repo.
    """
    repo = target_path.parent
    name = target_path.name

    common_dir = _git(repo, "rev-parse", "--git-common-dir")
    if common_dir is None or common_dir.returncode != 0:
        return None  # not a git repo, or no git on PATH: nothing to ignore

    tracked = _git(repo, "ls-files", "--error-unmatch", "--", name)
    if tracked is not None and tracked.returncode == 0:
        return (
            f"{target_path} is tracked in git, so learned patterns (including "
            f"absolute paths from this machine) are committed and shared with "
            f"your team. Run `git rm --cached {name}` to untrack it; the file "
            f"itself stays on disk."
        )

    ignored = _git(repo, "check-ignore", "-q", "--", name)
    if ignored is not None and ignored.returncode == 0:
        return None  # already covered by .gitignore or a previous run

    if dry_run:
        return None

    # Deliberately unanchored: a CLAUDE.local.md at any depth is personal, and
    # anchoring would need the path relative to the repo root, which differs
    # when the project is a subdirectory of a larger repo.
    # git shares info/exclude across linked worktrees via the common dir.
    common = Path(common_dir.stdout.strip() or ".git")
    git_dir = Path(os.path.abspath(common if common.is_absolute() else repo / common))
    exclude = git_dir / "info" / "exclude"
    try:
        exclude = fsutil.confined_path(exclude, root=git_dir)
        fsutil.makedirs_confined(exclude.parent, root=git_dir)
        prior = exclude.read_text(encoding="utf-8") if exclude.exists() else ""
        prefix = "" if not prior or prior.endswith("\n") else "\n"
        fsutil.write_text(
            exclude,
            f"{prior}{prefix}\n# Personal `headroom learn` output, not team-shared\n{name}\n",
            follow_symlinks=False,
            root=git_dir,
        )
    except OSError:
        return None  # read-only .git, exotic setup: the write is best-effort
    return None


# =============================================================================
# Claude Code Writer
# =============================================================================


class ClaudeCodeWriter(ContextWriter):
    """Writes learned patterns to CLAUDE.local.md and MEMORY.md for Claude Code.

    Project-level learnings default to ``CLAUDE.local.md`` rather than
    ``CLAUDE.md``: per Claude Code's memory convention ``CLAUDE.md`` is
    team-shared and checked into git, while ``CLAUDE.local.md`` is personal and
    gitignored by default. Learned patterns are personal-by-default (they hold
    machine-specific absolute paths and tool-discovery byproducts), so writing
    them to the shared file pollutes it for teammates (issue #1072).

    Pass an explicit target via :meth:`set_context_target` (CLI ``--target``) to
    override -- e.g. ``CLAUDE.md`` to opt back into the shared file.
    """

    def __init__(self, context_target: str | None = None) -> None:
        # Explicit write target for CONTEXT_FILE recs (overrides the default).
        self._context_target = context_target

    def set_context_target(self, context_target: str | None) -> None:
        """Override where CONTEXT_FILE recommendations are written.

        Accepts a path relative to the project root or an absolute path.
        """
        self._context_target = context_target

    def write(
        self,
        recommendations: list[Recommendation],
        project: ProjectInfo,
        dry_run: bool = True,
    ) -> WriteResult:
        result = WriteResult()
        result.dry_run = dry_run

        context_recs = [r for r in recommendations if r.target == RecommendationTarget.CONTEXT_FILE]
        memory_recs = [r for r in recommendations if r.target == RecommendationTarget.MEMORY_FILE]

        if context_recs:
            target_path = self._resolve_context_path(project)
            root = _project_write_root(target_path, project.project_path)
            if (
                root is None
                and self._context_target is not None
                and not Path(self._context_target).expanduser().is_absolute()
                and project.project_path != Path.home()
            ):
                # A relative --target must stay inside the project root.
                root = project.project_path
            if root is not None:
                target_path = fsutil.confined_path(target_path, root=root)
            # Only ever auto-ignore a file whose name marks it personal: an
            # explicit --target CLAUDE.md is a deliberate opt-in to the shared
            # file, and ~/.claude/CLAUDE.md may sit in a dotfiles repo.
            if target_path.name.endswith(".local.md"):
                tracked_warning = _ensure_git_ignored(target_path, dry_run)
                if tracked_warning:
                    result.warnings.append(tracked_warning)
            # Migrate any stale block left in the team-shared CLAUDE.md by older
            # headroom versions into the new target, then strip it from CLAUDE.md
            # so the shared file is no longer polluted. The target is written first,
            # with old and new learnings together; CLAUDE.md changes only after that
            # write succeeded, so a refused write loses nothing from either file.
            migrated = self._legacy_recommendations(project, target_path)
            new_sections = {_one_line(r.section) for r in context_recs}
            carried = [r for r in migrated or [] if _one_line(r.section) not in new_sections]
            if _write_block(result, target_path, context_recs + carried, dry_run, root=root) and (
                migrated is not None
            ):
                self._strip_legacy_block(project, target_path, result, dry_run)

        if memory_recs:
            memory_path = self._resolve_memory_path(project)
            _write_block(
                result,
                memory_path,
                memory_recs,
                dry_run,
                root=_project_write_root(memory_path, project.project_path),
            )

        return result

    def _resolve_context_path(self, project: ProjectInfo) -> Path:
        # Explicit --target wins over every default.
        if self._context_target is not None:
            target = Path(self._context_target).expanduser()
            return target if target.is_absolute() else project.project_path / target
        # The home directory's CLAUDE.md (~/.claude/CLAUDE.md, or
        # $CLAUDE_CONFIG_DIR/CLAUDE.md) is the user's personal global memory,
        # not a team-shared file, so keep writing there.
        if project.project_path == Path.home():
            return claude_config_dir() / "CLAUDE.md"
        # Project level: default to the gitignored, personal CLAUDE.local.md so
        # we never pollute the team-shared CLAUDE.md (issue #1072).
        return project.project_path / "CLAUDE.local.md"

    def _legacy_recommendations(
        self, project: ProjectInfo, target_path: Path
    ) -> list[Recommendation] | None:
        """Return the learnings of a stale headroom block in CLAUDE.md to move, or None.

        Only fires for the default project-level case (no explicit --target, not
        the home directory) when CLAUDE.md still carries a marker block and the
        new target doesn't yet own one. Changes no file.
        """
        legacy_path = project.project_path / "CLAUDE.md"
        if self._context_target is not None or project.project_path == Path.home():
            return None
        try:
            legacy_path = fsutil.confined_path(legacy_path, root=project.project_path)
        except OSError:
            return None
        if target_path == legacy_path or not legacy_path.exists():
            return None
        legacy_text = _read_text_tolerant(legacy_path)
        if _find_managed_block(legacy_text) is None:
            return None
        # If the target already owns a block, it is the source of truth -- don't
        # double-migrate or clobber accumulated learnings.
        if target_path.exists() and _find_managed_block(_read_text_tolerant(target_path)):
            return None
        return _parse_prior_recommendations(legacy_text)

    def _strip_legacy_block(
        self,
        project: ProjectInfo,
        target_path: Path,
        result: WriteResult,
        dry_run: bool,
    ) -> None:
        """Remove the migrated block from CLAUDE.md, once the target holds it.

        Records the cleaned CLAUDE.md and a warning on ``result``. Honors
        ``dry_run`` (no writes, warning still set).
        """
        legacy_path = project.project_path / "CLAUDE.md"
        root = project.project_path
        try:
            legacy_path = fsutil.confined_path(legacy_path, root=root)
        except OSError:
            return
        cleaned = _strip_marker_block(_read_text_tolerant(legacy_path))
        gitignore_hint = f" Ensure {target_path.name} is in your .gitignore so it stays personal."
        if cleaned:
            # CLAUDE.md has hand-written content too — keep it, drop only the block.
            result.add(legacy_path, cleaned)
            result.warnings.append(
                f"Moved Headroom learnings out of {legacy_path} into {target_path}: "
                f"CLAUDE.md is team-shared, so personal learnings now live in "
                f"{target_path.name}. Review the diff before committing.{gitignore_hint}"
            )
            if not dry_run:
                fsutil.write_text(legacy_path, cleaned, follow_symlinks=False, root=root)
        else:
            # CLAUDE.md held nothing but the Headroom block — remove the husk.
            result.warnings.append(
                f"Removed {legacy_path} (it contained only Headroom learnings) and "
                f"moved them into {target_path}.{gitignore_hint}"
            )
            if not dry_run:
                legacy_path.unlink()

    def _resolve_memory_path(self, project: ProjectInfo) -> Path:
        if project.memory_file:
            return project.memory_file
        return project.data_path / "memory" / "MEMORY.md"


# =============================================================================
# Codex Writer (OpenAI Codex CLI)
# =============================================================================


class CodexWriter(ContextWriter):
    """Writes learned patterns to AGENTS.md and instructions.md for Codex CLI."""

    def write(
        self,
        recommendations: list[Recommendation],
        project: ProjectInfo,
        dry_run: bool = True,
    ) -> WriteResult:
        result = WriteResult()
        result.dry_run = dry_run

        context_recs = [r for r in recommendations if r.target == RecommendationTarget.CONTEXT_FILE]
        memory_recs = [r for r in recommendations if r.target == RecommendationTarget.MEMORY_FILE]

        if context_recs:
            agents_md = project.context_file or (project.project_path / "AGENTS.md")
            _write_block(
                result,
                agents_md,
                context_recs,
                dry_run,
                root=_project_write_root(agents_md, project.project_path),
            )

        if memory_recs:
            instructions_md = project.memory_file or (project.data_path.parent / "instructions.md")
            _write_block(
                result,
                instructions_md,
                memory_recs,
                dry_run,
                root=_project_write_root(instructions_md, project.project_path),
            )

        return result


# =============================================================================
# Gemini Writer (Google Gemini CLI)
# =============================================================================


class GeminiWriter(ContextWriter):
    """Writes learned patterns to GEMINI.md or context target for Gemini CLI & Antigravity."""

    def __init__(self, context_target: str | None = None) -> None:
        self._context_target = context_target

    def set_context_target(self, context_target: str | None) -> None:
        """Override where CONTEXT_FILE recommendations are written."""
        self._context_target = context_target

    def context_path(self, project: ProjectInfo) -> Path:
        """Return the file CONTEXT_FILE recommendations are written to."""
        if self._context_target is not None:
            target = Path(self._context_target).expanduser()
            return target if target.is_absolute() else project.project_path / target
        return project.context_file or (project.project_path / "GEMINI.md")

    def write(
        self,
        recommendations: list[Recommendation],
        project: ProjectInfo,
        dry_run: bool = True,
    ) -> WriteResult:
        result = WriteResult()
        result.dry_run = dry_run

        if not recommendations:
            return result

        gemini_md = self.context_path(project)
        root = _project_write_root(gemini_md, project.project_path)
        if (
            root is None
            and self._context_target is not None
            and not Path(self._context_target).expanduser().is_absolute()
            and project.project_path != Path.home()
        ):
            # A relative --target must stay inside the project root.
            root = project.project_path
        _write_block(result, gemini_md, recommendations, dry_run, root=root)

        return result


# =============================================================================
# Grok Writer (Grok CLI)
# =============================================================================


class GrokWriter(ContextWriter):
    """Writes learned patterns to GROK.md for Grok CLI."""

    def write(
        self,
        recommendations: list[Recommendation],
        project: ProjectInfo,
        dry_run: bool = True,
    ) -> WriteResult:
        result = WriteResult()
        result.dry_run = dry_run

        if not recommendations:
            return result

        grok_md = project.context_file or (project.project_path / "GROK.md")
        _write_block(
            result,
            grok_md,
            recommendations,
            dry_run,
            root=_project_write_root(grok_md, project.project_path),
        )

        return result
