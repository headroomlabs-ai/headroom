"""Base class and shared utilities for agent-native memory writers.

Writers convert Headroom memory entries into agent-specific file formats.
The base class handles token budgeting, deduplication, marker management,
and priority ranking. Subclasses implement format-specific rendering.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ...managed_block import (
    LINE,
    MARKDOWN,
    block_pattern,
    close_open_fence,
    find_managed_block,
    sanitize_block_text,
)

# Marker delimiters for Headroom-managed sections (matches learn/writer.py).
# Same block pattern and same content sanitising: memory content is
# extracted from conversations, so it is as attacker-influenced as tool output.
MARKER_START = "<!-- headroom:memory:start -->"
MARKER_END = "<!-- headroom:memory:end -->"
MARKER_PATTERN = block_pattern(MARKER_START, MARKER_END)

logger = logging.getLogger(__name__)


@dataclass
class MemoryEntry:
    """A memory entry to be written to an agent's file.

    Simplified view of HierarchicalMemory's Memory model,
    focused on what writers need.
    """

    content: str
    importance: float = 0.5
    category: str = ""  # error_recovery, environment, preference, architecture
    entity_refs: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    last_accessed: float = 0.0
    access_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    memory_id: str = ""

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.content.encode()).hexdigest()[:16]

    @property
    def score(self) -> float:
        """Combined score for ranking: importance × recency × access."""
        # Clamp to non-negative: a future created_at (clock skew, a timestamp
        # set on another machine) otherwise drives the denominator to zero at
        # exactly +10 days (ZeroDivisionError) and negative past that, inverting
        # the ranking. A future memory is treated as brand new (no decay), which
        # matches memory_rank_policy.memory_recency_factor.
        age_days = max(0.0, (time.time() - self.created_at) / 86400)
        recency = 1.0 / (1.0 + age_days * 0.1)  # Decay over ~10 days
        access_boost = min(1.0, 0.5 + self.access_count * 0.1)
        return self.importance * recency * access_boost


@dataclass
class ExportResult:
    """Result of a memory export operation."""

    files_written: list[Path] = field(default_factory=list)
    content_by_file: dict[str, str] = field(default_factory=dict)  # path → content
    memories_exported: int = 0
    memories_skipped_dedup: int = 0
    memories_skipped_budget: int = 0
    dry_run: bool = True
    warnings: list[str] = field(default_factory=list)  # files left unchanged, and why


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token for English."""
    return len(text) // 4


class AgentWriter(ABC):
    """Base class for agent-native memory writers.

    Subclasses implement:
    - format_memories(): render memories in agent-specific format
    - default_paths(): where to write for this agent
    - agent_name: human-readable agent name
    """

    # Subclasses set these
    agent_name: str = "generic"
    default_token_budget: int = 3000  # Max tokens for the memory section

    def __init__(
        self,
        project_path: Path | None = None,
        token_budget: int | None = None,
    ) -> None:
        self._project_path = project_path or Path.cwd()
        self._token_budget = token_budget or self.default_token_budget

    def export(
        self,
        memories: list[MemoryEntry],
        output_path: Path | None = None,
        dry_run: bool = True,
    ) -> ExportResult:
        """Export memories to agent-native format.

        Args:
            memories: Memory entries to export.
            output_path: Override output path (uses default if None).
            dry_run: If True, don't write files.

        Returns:
            ExportResult with files written and stats.
        """
        result = ExportResult(dry_run=dry_run)

        if not memories:
            return result

        # Rank by combined score
        ranked = sorted(memories, key=lambda m: m.score, reverse=True)

        # Deduplicate by content hash
        seen_hashes: set[str] = set()
        unique: list[MemoryEntry] = []
        for m in ranked:
            h = m.content_hash
            if h in seen_hashes:
                result.memories_skipped_dedup += 1
                continue
            seen_hashes.add(h)
            unique.append(m)

        # Apply token budget
        budgeted: list[MemoryEntry] = []
        tokens_used = 0
        for m in unique:
            entry_tokens = _estimate_tokens(m.content) + 10  # overhead
            if tokens_used + entry_tokens > self._token_budget:
                result.memories_skipped_budget += 1
                continue
            tokens_used += entry_tokens
            budgeted.append(m)

        if not budgeted:
            return result

        # Format in agent-specific way, then make sure nothing in the memory
        # text can close our markers or hide itself from the reader.
        # A memory may end inside an unclosed code fence; left open, the fence would swallow the
        # end marker and the next export could no longer find (and replace) this section.
        formatted = _keep_findable(
            close_open_fence(sanitize_block_text(self.format_memories(budgeted)))
        )

        # Wrap in markers
        section = f"{MARKER_START}\n{formatted}\n{MARKER_END}"

        # Determine output path
        target = output_path or self.default_path()

        # Merge into existing file
        full_content = _merge_section(target, section)
        span = find_managed_block(full_content, MARKER_START, MARKER_END)
        if span is None or full_content[span[0] : span[1]] != section:
            # Raw HTML or a code fence the file leaves open would hide the section: the
            # next export could not find it and would add another copy every time.
            warning = (
                f"Left {target} unchanged: raw HTML or a code fence in it that is never "
                f"closed (such as <pre> without </pre>, or ``` without its closing fence) "
                f"would hide the Headroom memory section, so it could be neither found nor "
                f"replaced. Close or remove it, then export again."
            )
            logger.warning("Skipping memory export: %s", warning)
            result.warnings.append(warning)
            return result

        result.files_written.append(target)
        result.content_by_file[str(target)] = full_content
        result.memories_exported = len(budgeted)

        if not dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(full_content, encoding="utf-8", newline="\n")

        return result

    @abstractmethod
    def format_memories(self, memories: list[MemoryEntry]) -> str:
        """Format memories in agent-specific format.

        Args:
            memories: Ranked, deduped, budget-constrained memory entries.

        Returns:
            Formatted string ready to be wrapped in markers and written.
        """
        ...

    @abstractmethod
    def default_path(self) -> Path:
        """Default output path for this agent."""
        ...


def _keep_findable(formatted: str) -> str:
    """``formatted`` with raw HTML that would swallow the end marker neutralised.

    Memory content is transcript-derived. Raw HTML left open (``<pre>``, ``<script>`` ...
    with no closing tag) runs to the end marker, and the section could never be found
    and replaced again. As ``headroom learn`` does for its section, only the ``<`` that
    opens the HTML block holding the end marker becomes ``&lt;``, until the section is
    found whole; every other line stays as it is.
    """
    for _ in range(formatted.count("\n") + 1):
        section = f"{MARKER_START}\n{formatted}\n{MARKER_END}"
        if find_managed_block(section, MARKER_START, MARKER_END) == (0, len(section)):
            break
        last = len(LINE.findall(section)) - 1  # the end marker line
        opener = next(
            (
                token.map[0]
                for token in MARKDOWN.parse(section)
                if token.type == "html_block"
                and token.level == 0
                and token.map is not None
                and 0 < token.map[0] <= last < token.map[1]
            ),
            None,
        )
        if opener is None:
            break
        parts = re.split(r"(\r\n|\r|\n)", formatted)
        line = 2 * (opener - 1)  # section line 0 is the start marker
        if line >= len(parts):
            break
        parts[line] = parts[line].replace("<", "&lt;", 1)
        formatted = close_open_fence("".join(parts))
    return formatted


def _merge_section(file_path: Path, section: str) -> str:
    """Merge a marker-delimited section into an existing file.

    The managed block is found with the CommonMark reading ``headroom learn`` uses
    (:func:`headroom.managed_block.find_managed_block`): markers quoted in prose, in a
    code block or in a longer HTML block are a user's example and are never replaced.
    """
    if file_path.exists():
        existing = file_path.read_text(encoding="utf-8")
        span = find_managed_block(existing, MARKER_START, MARKER_END)
        if span:
            return existing[: span[0]] + section + existing[span[1] :]
        return existing.rstrip() + "\n\n" + section + "\n"
    return section + "\n"
