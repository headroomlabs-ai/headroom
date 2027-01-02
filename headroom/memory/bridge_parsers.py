"""Markdown memory file parsers for various foundational model formats.

Parses markdown files into structured sections that can be imported into
Headroom's semantic memory system. Supports:
- Claude Code MEMORY.md format (## headers + bullet facts)
- ChatGPT flat fact list (one fact per line)
- Generic structured markdown (any # headers + content)

All parsers are pure functions with no external dependencies.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ParsedSection:
    """A section parsed from a markdown memory file.

    Represents one logical chunk: a heading and its bullet content.
    """

    heading: str  # The heading text (empty for top-level/no heading)
    heading_level: int  # 1-6, or 0 for no heading
    content: str  # The full text content of this section
    facts: list[str]  # Individual facts (one per bullet)
    entities: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    content_hash: str = ""

    def __post_init__(self) -> None:
        if not self.content_hash and self.content:
            self.content_hash = hashlib.sha256(self.content.encode()).hexdigest()


@dataclass
class ParsedFile:
    """Complete parsed representation of a memory file."""

    path: str
    format: str  # "claude_code", "chatgpt", "generic"
    sections: list[ParsedSection]
    file_hash: str
    raw_content: str


# ---------------------------------------------------------------------------
# Entity extraction (lightweight, no LLM)
# ---------------------------------------------------------------------------

# Common words to skip when extracting capitalized phrases
_STOP_WORDS = frozenset(
    {
        "The",
        "This",
        "That",
        "These",
        "Those",
        "When",
        "Where",
        "What",
        "Which",
        "Who",
        "How",
        "Why",
        "And",
        "But",
        "For",
        "Not",
        "With",
        "From",
        "Into",
        "Over",
        "Under",
        "After",
        "Before",
        "Between",
        "Through",
        "During",
        "About",
        "Against",
        "Each",
        "Every",
        "Some",
        "Any",
        "All",
        "Most",
        "Other",
        "Such",
        "Only",
        "Also",
        "Very",
        "Just",
        "Then",
        "Than",
        "Both",
        "Even",
        "Still",
        "Here",
        "There",
        "Once",
        "Note",
        "See",
        "Use",
        "New",
        "Key",
        "Important",
        "Direct",
        "Native",
        "Managed",
        "Full",
        "Main",
        "Relevant",
    }
)


def extract_entities_from_text(text: str) -> list[str]:
    """Extract likely entity names from text using heuristics.

    Looks for:
    - Bold text (**entity**)
    - Capitalized multi-word sequences (Proper Nouns)
    - Text before colons in "Key: Value" patterns

    Returns deduplicated list of entity names.
    """
    entities: set[str] = set()

    # 1. Bold text: **entity**
    for match in re.finditer(r"\*\*([^*]+)\*\*", text):
        entity = match.group(1).strip()
        if entity and len(entity) < 100:
            entities.add(entity)

    # 2. Capitalized multi-word sequences (2+ words, both capitalized)
    for match in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", text):
        phrase = match.group(1).strip()
        words = phrase.split()
        # Skip if first word is a stop word
        if words[0] not in _STOP_WORDS and len(phrase) < 80:
            entities.add(phrase)

    # 3. Single capitalized words that look like proper nouns / tech names
    # Must be at least 2 chars, not at start of sentence
    for match in re.finditer(r"(?<=[a-z.,;:]\s)([A-Z][a-zA-Z0-9]+)\b", text):
        word = match.group(1)
        if word not in _STOP_WORDS and len(word) >= 2:
            entities.add(word)

    # 4. CamelCase or ALL_CAPS identifiers (tech/code names)
    for match in re.finditer(r"\b([A-Z][a-z]+[A-Z][a-zA-Z]*)\b", text):
        entities.add(match.group(1))
    for match in re.finditer(r"\b([A-Z][A-Z_]{2,})\b", text):
        word = match.group(1)
        if word not in {"THE", "AND", "BUT", "FOR", "NOT", "WITH", "FROM"}:
            entities.add(word)

    return sorted(entities)


def extract_relationships_from_section(
    section: ParsedSection,
) -> list[dict[str, str]]:
    """Extract relationships from a parsed section using pattern matching.

    Looks for patterns like:
    - "X: Y" -> (X, "is", Y)
    - "X uses Y" -> (X, "uses", Y)
    - "X at Y" -> (X, "located_at", Y)

    Returns list of {"source": ..., "relationship": ..., "destination": ...}
    """
    relationships: list[dict[str, str]] = []

    # Pattern: **Key**: Value (common in Claude Code MEMORY.md)
    for match in re.finditer(r"\*\*([^*]+)\*\*:\s*(.+?)(?:\n|$)", section.content):
        key = match.group(1).strip()
        value = match.group(2).strip()
        if key and value and len(key) < 80 and len(value) < 200:
            relationships.append({"source": key, "relationship": "is", "destination": value})

    # Pattern: "X uses Y", "X with Y", "X via Y"
    # Word runs start at a word boundary (`\b`), so the scanner never restarts
    # inside a long token — without the anchor, each character of a long word
    # (base64 blob, minified line, hash) retries a growing `\w+` prefix and the
    # scan costs O(n^2) in the token length (#4370). The anchor keeps `\w+`
    # unbounded, so a name of any length still binds whole instead of being
    # cut to a fixed-size slice (review finding on the PR).
    verb_patterns = [
        (r"\b(\w+(?:\s+\w+)?)\s+uses\s+(\w+(?:\s+\w+)?)", "uses"),
        (r"\b(\w+(?:\s+\w+)?)\s+requires\s+(\w+(?:\s+\w+)?)", "requires"),
        (r"\b(\w+(?:\s+\w+)?)\s+integrates\s+with\s+(\w+(?:\s+\w+)?)", "integrates_with"),
        (r"\b(\w+(?:\s+\w+)?)\s+depends\s+on\s+(\w+(?:\s+\w+)?)", "depends_on"),
    ]
    for pattern, rel_type in verb_patterns:
        for match in re.finditer(pattern, section.content, re.IGNORECASE):
            source = match.group(1).strip()
            dest = match.group(2).strip()
            if source and dest:
                relationships.append(
                    {"source": source, "relationship": rel_type, "destination": dest}
                )

    return relationships


# ---------------------------------------------------------------------------
# Format detection & fenced code blocks
# ---------------------------------------------------------------------------

_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_ATX_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*))?$")
_PRE_OPEN_RE = re.compile(r"^ {0,3}<pre(?:\s|>|$)", re.IGNORECASE)
_PRE_CLOSE_RE = re.compile(r"</pre>", re.IGNORECASE)
_THEMATIC_BREAK_RE = re.compile(r"^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$")
_BLOCKQUOTE_RE = re.compile(r"^ {0,3}> ?(.*)$")
_LIST_ITEM_RE = re.compile(r"^( {0,3})([-+*]|\d{1,9}[.)])(?:([ \t]+)(.*))?$")


@dataclass
class _ListLevel:
    content_indent: int
    marker_kind: str


@dataclass
class _BlockState:
    fence: tuple[str, int] | None = None
    fence_indent: int = 0
    in_pre: bool = False
    pre_indent: int = 0
    list_stack: list[_ListLevel] = field(default_factory=list)
    in_paragraph: bool = False
    block_id: int = 0


def _next_fence_state(
    line: str,
    active_fence: tuple[str, int] | None,
) -> tuple[tuple[str, int] | None, bool]:
    """Update CommonMark fenced code block state for a single line.

    Returns ``(new_fence_state, is_fence_or_inside)`` where the boolean is
    True for opening/closing fence lines and any lines inside a fence.
    """
    if active_fence is None:
        match = _FENCE_OPEN_RE.match(line)
        if not match:
            return None, False
        marker, info = match.group(1), match.group(2)
        fence_char = marker[0]
        if fence_char == "`" and "`" in info:
            return None, False
        return (fence_char, len(marker)), True

    fence_char, min_len = active_fence
    if re.match(rf"^ {{0,3}}{re.escape(fence_char)}{{{min_len},}}[ \t]*$", line):
        return None, True
    return active_fence, True


def _split_leading_whitespace(line: str) -> tuple[int, str]:
    """Return leading indentation width in columns (4-space tab stops) and remainder."""
    cols = 0
    for i, ch in enumerate(line):
        if ch == " ":
            cols += 1
        elif ch == "\t":
            cols += 4 - (cols % 4)
        else:
            return cols, line[i:]
    return cols, ""


def _list_content_indent(
    lead: str,
    marker: str,
    sep: str | None,
    rest: str | None,
    base_col: int = 0,
) -> int:
    """Return CommonMark list item content column offset relative to ``base_col``."""
    rel_marker_end = len(lead) + len(marker)
    if not sep or not rest:
        return rel_marker_end + 1
    marker_col = base_col + rel_marker_end
    col = marker_col
    for ch in sep:
        col += 4 - (col % 4) if ch == "\t" else 1
    sep_cols = col - marker_col
    return rel_marker_end + (1 if sep_cols > 4 else sep_cols)


def _reindent_for_matching(line: str, strip_cols: int) -> str:
    """Rebuild leading indentation as spaces after stripping ``strip_cols`` columns."""
    leading_cols, content = _split_leading_whitespace(line)
    if not content:
        return ""
    residual = max(0, leading_cols - strip_cols)
    return (" " * residual) + content


def _can_interrupt_paragraph(
    marker: str,
    sep: str | None,
    rest: str | None,
) -> bool:
    """Return True if a list marker can interrupt an active CommonMark paragraph."""
    if not sep or not rest or not rest.strip():
        return False
    if marker[-1] in {".", ")"}:
        return int(marker[:-1]) == 1
    return True


def _quote_ends_in_paragraph(quoted: str) -> bool:
    """Return True if a blockquote line ends inside paragraph text."""
    rest = quoted
    while True:
        if (nested_quote := _BLOCKQUOTE_RE.match(rest)) is not None:
            rest = nested_quote.group(1)
            continue
        if _THEMATIC_BREAK_RE.match(rest) is not None:
            return False
        list_match = _LIST_ITEM_RE.match(rest)
        if list_match is not None:
            rest = list_match.group(4) or ""
            continue
        break
    return bool(rest.strip()) and not (
        _ATX_HEADING_RE.match(rest) is not None
        or _PRE_OPEN_RE.match(rest) is not None
        or _next_fence_state(rest, None)[1]
    )


def _advance_block_state(
    line: str,
    state: _BlockState,
) -> tuple[bool, re.Match[str] | None]:
    """Advance markdown block state across fences, ``<pre>`` blocks, and lists.

    Returns ``(is_verbatim_block, top_level_atx_heading_match)``.
    """
    stripped = line.strip()
    leading, _ = _split_leading_whitespace(line)

    if state.fence is not None:
        if stripped and leading < state.fence_indent:
            # Dedented non-blank line closes the fence and any tighter enclosing lists.
            state.fence = None
            state.fence_indent = 0
            state.in_paragraph = False
        else:
            next_fence, _ = _next_fence_state(
                _reindent_for_matching(line, state.fence_indent),
                state.fence,
            )
            if next_fence is None:
                state.fence = None
                state.fence_indent = 0
            state.in_paragraph = False
            return True, None

    if state.in_pre:
        if stripped and leading < state.pre_indent:
            # Dedented non-blank line closes the <pre> block and any tighter enclosing lists.
            state.in_pre = False
            state.pre_indent = 0
            state.in_paragraph = False
        else:
            if _PRE_CLOSE_RE.search(line):
                state.in_pre = False
                state.pre_indent = 0
            state.in_paragraph = False
            return True, None

    if not stripped:
        state.in_paragraph = False
        return False, None

    candidate_stack = list(state.list_stack)
    popped_kind: str | None = None
    while candidate_stack and leading < candidate_stack[-1].content_indent:
        popped_kind = candidate_stack.pop().marker_kind

    container_indent = candidate_stack[-1].content_indent if candidate_stack else 0
    inner_line = _reindent_for_matching(line, container_indent) if container_indent else line
    committed_stack = False

    while True:
        if _THEMATIC_BREAK_RE.match(inner_line):
            if not committed_stack:
                state.list_stack = candidate_stack
            state.in_paragraph = False
            return False, None
        list_match = _LIST_ITEM_RE.match(inner_line)
        if not list_match:
            break
        lead, marker, sep, rest = (
            list_match.group(1),
            list_match.group(2),
            list_match.group(3),
            list_match.group(4),
        )
        kind = marker[-1]
        is_same_list_continuation = popped_kind is not None and kind == popped_kind
        if (
            state.in_paragraph
            and not is_same_list_continuation
            and not _can_interrupt_paragraph(marker, sep, rest)
        ):
            break
        if not committed_stack:
            state.list_stack = candidate_stack
            committed_stack = True
        popped_kind = None
        state.in_paragraph = False
        rel_content_indent = _list_content_indent(
            lead, marker, sep, rest, base_col=container_indent
        )
        marker_col = container_indent + len(lead) + len(marker)
        container_indent += rel_content_indent
        state.list_stack.append(_ListLevel(container_indent, kind))
        if not sep or not rest:
            return False, None
        sep_end = marker_col
        for ch in sep:
            sep_end += 4 - (sep_end % 4) if ch == "\t" else 1
        inner_line = (" " * max(0, sep_end - container_indent)) + rest

    if _PRE_OPEN_RE.match(inner_line):
        if not committed_stack:
            state.list_stack = candidate_stack
        state.block_id += 1
        state.in_pre = not bool(_PRE_CLOSE_RE.search(inner_line))
        state.pre_indent = container_indent if state.in_pre else 0
        state.in_paragraph = False
        return True, None

    next_fence, in_fence = _next_fence_state(inner_line, None)
    if in_fence:
        if not committed_stack:
            state.list_stack = candidate_stack
        state.block_id += 1
        state.fence = next_fence
        state.fence_indent = container_indent
        state.in_paragraph = False
        return True, None

    header_match = _ATX_HEADING_RE.match(inner_line)
    if header_match:
        if not committed_stack:
            state.list_stack = candidate_stack
        state.in_paragraph = False
        return False, header_match if not state.list_stack else None

    blockquote_match = _BLOCKQUOTE_RE.match(inner_line)
    if blockquote_match:
        if not committed_stack:
            state.list_stack = candidate_stack
        state.in_paragraph = _quote_ends_in_paragraph(blockquote_match.group(1))
        return False, None

    if not state.in_paragraph and not committed_stack:
        # Preserve open list levels on lazy paragraph continuation lines.
        state.list_stack = candidate_stack
    state.in_paragraph = True
    return False, None


def detect_format(content: str) -> str:
    """Auto-detect the markdown memory format.

    Returns:
        "claude_code", "chatgpt", or "generic"
    """
    if not content.strip():
        return "generic"
    lines = content.splitlines()

    has_headers = False
    has_h2_headers = False
    has_bullets = False
    has_block = False
    short_line_count = 0
    total_lines = 0
    block_state = _BlockState()

    for line in lines:
        in_block, header_match = _advance_block_state(line, block_state)
        has_block = has_block or in_block
        stripped = line.strip()
        if not stripped:
            continue
        total_lines += 1

        if not in_block:
            if header_match:
                has_headers = True
                if len(header_match.group(1)) == 2:
                    has_h2_headers = True
            if stripped.startswith("- "):
                has_bullets = True
        if len(stripped) < 120:
            short_line_count += 1

    # Claude Code: ## headers + bullets, often with **bold** keys
    if has_h2_headers and has_bullets:
        return "claude_code"

    # ChatGPT: mostly short lines, no headers or fenced/preformatted code, looks like flat facts
    if total_lines > 0 and not has_headers and not has_block:
        short_ratio = short_line_count / total_lines
        if short_ratio > 0.8 and total_lines >= 2:
            return "chatgpt"

    return "generic"


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------


def _compute_file_hash(content: str) -> str:
    """Compute SHA-256 hash of file content."""
    return hashlib.sha256(content.encode()).hexdigest()


def parse_claude_code_memory(content: str, file_path: str = "") -> ParsedFile:
    """Parse Claude Code MEMORY.md format.

    Structure: markdown with # and ## headers, bullet lists with optional **bold** keys.

    Example:
        # Project Memory

        ## Project Overview
        - **Headroom**: Context optimization layer
        - **Repos**: OSS at ~/claude-projects/headroom

        ## Key Architecture
        - 186 Python files, 34 packages
    """
    file_hash = _compute_file_hash(content)
    sections: list[ParsedSection] = []

    current_heading = ""
    current_level = 0
    current_lines: list[str] = []

    def flush_section() -> None:
        if not current_lines and not current_heading:
            return
        section_content = "\n".join(current_lines).strip()
        if not section_content and not current_heading:
            return

        facts = []
        fact_state = _BlockState()
        for line in current_lines:
            in_block, _ = _advance_block_state(line, fact_state)
            if in_block:
                continue
            stripped = line.strip()
            if stripped.startswith("- "):
                fact = stripped[2:].strip()
                if fact:
                    facts.append(fact)

        entities = extract_entities_from_text(section_content) if section_content else []

        sections.append(
            ParsedSection(
                heading=current_heading,
                heading_level=current_level,
                content=section_content,
                facts=facts,
                entities=entities,
                metadata={"source_format": "claude_code"},
            )
        )

    block_state = _BlockState()
    for line in content.splitlines():
        in_block, header_match = _advance_block_state(line, block_state)
        if not in_block and header_match:
            flush_section()
            current_level = len(header_match.group(1))
            current_heading = (header_match.group(2) or "").strip()
            current_lines = []
        else:
            current_lines.append(line)

    flush_section()

    return ParsedFile(
        path=file_path,
        format="claude_code",
        sections=sections,
        file_hash=file_hash,
        raw_content=content,
    )


def parse_chatgpt_facts(content: str, file_path: str = "") -> ParsedFile:
    """Parse ChatGPT-style flat fact list.

    Structure: one fact per line, optionally prefixed with -.

    Example:
        User prefers Python
        User works at Netflix
        - User likes dark mode
    """
    file_hash = _compute_file_hash(content)
    facts: list[str] = []

    for line in content.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        # Strip optional bullet prefix
        if stripped.startswith("- "):
            stripped = stripped[2:].strip()
        if stripped:
            facts.append(stripped)

    all_content = "\n".join(facts)
    entities = extract_entities_from_text(all_content) if facts else []

    sections = (
        [
            ParsedSection(
                heading="",
                heading_level=0,
                content=all_content,
                facts=facts,
                entities=entities,
                metadata={"source_format": "chatgpt"},
            )
        ]
        if facts
        else []
    )

    return ParsedFile(
        path=file_path,
        format="chatgpt",
        sections=sections,
        file_hash=file_hash,
        raw_content=content,
    )


def parse_generic_markdown(content: str, file_path: str = "") -> ParsedFile:
    """Parse generic structured markdown.

    Handles any markdown with #-###### headers and content below.
    Groups content by nearest heading.
    """
    file_hash = _compute_file_hash(content)
    sections: list[ParsedSection] = []

    current_heading = ""
    current_level = 0
    current_lines: list[str] = []

    def flush_section() -> None:
        if not current_lines and not current_heading:
            return
        section_content = "\n".join(current_lines).strip()
        if not section_content and not current_heading:
            return

        facts: list[str] = []
        fact_state = _BlockState()
        block_buf: list[str] = []
        active_block_id = 0
        for line in current_lines:
            in_block, _ = _advance_block_state(line, fact_state)
            if in_block:
                if block_buf and fact_state.block_id != active_block_id:
                    facts.append("\n".join(block_buf))
                    block_buf = []
                active_block_id = fact_state.block_id
                block_buf.append(line)
                if fact_state.fence is None and not fact_state.in_pre:
                    facts.append("\n".join(block_buf))
                    block_buf = []
                continue
            if block_buf:
                facts.append("\n".join(block_buf))
                block_buf = []
            stripped = line.strip()
            if stripped.startswith("- "):
                fact = stripped[2:].strip()
                if fact:
                    facts.append(fact)
            elif stripped:
                # Non-bullet, non-empty lines (including #tags/#123) are also facts in generic mode
                facts.append(stripped)
        if block_buf:
            facts.append("\n".join(block_buf))

        entities = extract_entities_from_text(section_content) if section_content else []

        sections.append(
            ParsedSection(
                heading=current_heading,
                heading_level=current_level,
                content=section_content,
                facts=facts,
                entities=entities,
                metadata={"source_format": "generic"},
            )
        )

    block_state = _BlockState()
    for line in content.splitlines():
        in_block, header_match = _advance_block_state(line, block_state)
        if not in_block and header_match:
            flush_section()
            current_level = len(header_match.group(1))
            current_heading = (header_match.group(2) or "").strip()
            current_lines = []
        else:
            current_lines.append(line)

    flush_section()

    return ParsedFile(
        path=file_path,
        format="generic",
        sections=sections,
        file_hash=file_hash,
        raw_content=content,
    )


def parse_markdown(
    content: str,
    file_path: str = "",
    format: str | None = None,
) -> ParsedFile:
    """Parse a markdown memory file, auto-detecting format if not specified.

    Args:
        content: The markdown file content.
        file_path: Path to the source file (for metadata).
        format: Force a specific format ("claude_code", "chatgpt", "generic").
                If None, auto-detects.

    Returns:
        ParsedFile with structured sections.
    """
    if format is None or format == "auto":
        format = detect_format(content)

    if format == "claude_code":
        return parse_claude_code_memory(content, file_path)
    elif format == "chatgpt":
        return parse_chatgpt_facts(content, file_path)
    else:
        return parse_generic_markdown(content, file_path)
