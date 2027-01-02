"""Tests for agent-native memory writers."""

from __future__ import annotations

import asyncio
import importlib
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from headroom.memory.writers.base import (
    MARKER_END,
    MARKER_START,
    MemoryEntry,
    _estimate_tokens,
    _merge_section,
)
from headroom.memory.writers.claude_writer import ClaudeCodeMemoryWriter
from headroom.memory.writers.codex_writer import CodexMemoryWriter
from headroom.memory.writers.cursor_writer import CursorMemoryWriter
from headroom.memory.writers.generic_writer import GenericMemoryWriter


def test_importing_the_writers_package_warns_deprecated(monkeypatch: pytest.MonkeyPatch) -> None:
    # Restore both the sys.modules entry and the parent attribute afterwards, so
    # later tests see the original package object whatever the import form.
    import headroom.memory

    monkeypatch.delitem(sys.modules, "headroom.memory.writers", raising=False)
    monkeypatch.delattr(headroom.memory, "writers", raising=False)
    with pytest.warns(DeprecationWarning, match="headroom.memory.writers is deprecated"):
        importlib.import_module("headroom.memory.writers")


# =============================================================================
# Test Data
# =============================================================================


def _make_entries(count: int = 5) -> list[MemoryEntry]:
    """Create test memory entries."""
    entries = []
    categories = ["error_recovery", "environment", "preference", "architecture"]
    for i in range(count):
        entries.append(
            MemoryEntry(
                content=f"Test memory entry {i}: use pytest not unittest",
                importance=0.5 + (i % 3) * 0.15,
                category=categories[i % len(categories)],
                entity_refs=[f"/path/to/file{i}.py"],
                created_at=time.time() - i * 3600,  # Each an hour older
                access_count=max(0, 3 - i),
            )
        )
    return entries


# =============================================================================
# Base / Shared Tests
# =============================================================================


class TestMemoryEntry:
    def test_score_calculation(self):
        entry = MemoryEntry(
            content="test",
            importance=0.9,
            created_at=time.time(),  # Just now
            access_count=5,
        )
        assert entry.score > 0.5  # High importance + recent + accessed

    def test_score_decays_with_age(self):
        recent = MemoryEntry(content="new", importance=0.9, created_at=time.time())
        old = MemoryEntry(content="old", importance=0.9, created_at=time.time() - 30 * 86400)
        assert recent.score > old.score

    def test_score_handles_future_timestamp(self):
        # A future created_at (clock skew, a timestamp written on another
        # machine) drove recency = 1/(1 + age_days*0.1) to a divide-by-zero at
        # exactly +10 days and negative past that, inverting the ranking. Age is
        # now clamped to >= 0, so a future memory scores like a brand-new one.
        now = time.time()
        boom = MemoryEntry(content="future", importance=0.9, created_at=now + 10 * 86400)
        far_future = MemoryEntry(content="far", importance=0.9, created_at=now + 30 * 86400)
        fresh = MemoryEntry(content="fresh", importance=0.9, created_at=now)

        assert boom.score > 0  # no ZeroDivisionError at exactly +10 days
        assert far_future.score > 0  # not negative past +10 days
        # Any future timestamp clamps to age 0, so all future memories score
        # identically to a brand-new one (never better than a real fresh one).
        assert far_future.score == boom.score
        assert far_future.score >= fresh.score

    def test_content_hash(self):
        e1 = MemoryEntry(content="same content")
        e2 = MemoryEntry(content="same content")
        assert e1.content_hash == e2.content_hash

    def test_different_hash(self):
        e1 = MemoryEntry(content="content A")
        e2 = MemoryEntry(content="content B")
        assert e1.content_hash != e2.content_hash


class TestTokenEstimate:
    def test_rough_estimate(self):
        assert _estimate_tokens("hello world") > 0
        assert _estimate_tokens("a" * 400) == 100  # ~4 chars per token


class TestMergeSection:
    def test_new_file(self, tmp_path: Path):
        nonexistent = tmp_path / "new.md"
        result = _merge_section(nonexistent, "new section")
        assert result == "new section\n"

    def test_append_to_existing(self, tmp_path: Path):
        existing = tmp_path / "existing.md"
        existing.write_text("# Existing Content\n\nSome stuff here.")
        result = _merge_section(existing, "new section")
        assert "# Existing Content" in result
        assert "new section" in result

    def test_replace_existing_markers(self, tmp_path: Path):
        existing = tmp_path / "marked.md"
        existing.write_text(f"# Header\n\n{MARKER_START}\nold content\n{MARKER_END}\n\n# Footer")
        result = _merge_section(existing, f"{MARKER_START}\nnew content\n{MARKER_END}")
        assert "new content" in result
        assert "old content" not in result
        assert "# Header" in result
        assert "# Footer" in result

    def test_replace_existing_markers_handles_literal_backslashes(self, tmp_path: Path):
        existing = tmp_path / "marked.md"
        existing.write_text(f"# Header\n\n{MARKER_START}\nold content\n{MARKER_END}\n")
        section = f"{MARKER_START}\n- Keep C:\\Users\\john.doe\\repo and literal \\u\n{MARKER_END}"

        result = _merge_section(existing, section)

        assert r"C:\Users\john.doe\repo" in result
        assert r"literal \u" in result
        assert "old content" not in result

    def test_block_quoted_in_a_code_fence_is_kept(self, tmp_path: Path):
        example = f"```markdown\n{MARKER_START}\nexample\n{MARKER_END}\n```"
        existing = tmp_path / "notes.md"
        existing.write_text(f"# Notes\n\n{example}\n")
        result = _merge_section(existing, f"{MARKER_START}\nnew content\n{MARKER_END}")
        assert example in result
        assert result.endswith(f"{MARKER_START}\nnew content\n{MARKER_END}\n")

    def test_inline_start_marker_example_is_never_paired(self, tmp_path: Path):
        notes = f"# Notes\n\nHeadroom opens its block with {MARKER_START} on its own line.\n\nKeep this.\n"
        existing = tmp_path / "notes.md"
        existing.write_text(notes)
        for content in ("first", "second"):
            existing.write_text(
                _merge_section(existing, f"{MARKER_START}\n{content}\n{MARKER_END}")
            )
        result = existing.read_text()
        assert result.startswith(notes.rstrip())
        assert "first" not in result
        assert result.count("second") == 1

    @pytest.mark.parametrize(
        "line",
        ["```inline code``` at the start of a line", "\t```", "\t~~~"],
        ids=["inline", "tab_backticks", "tab_tildes"],
    )
    def test_line_that_is_not_a_fence_does_not_hide_the_block(self, tmp_path: Path, line: str):
        existing = tmp_path / "notes.md"
        existing.write_text(f"{line}\n\n{MARKER_START}\nold content\n{MARKER_END}\n")
        result = _merge_section(existing, f"{MARKER_START}\nnew content\n{MARKER_END}")
        assert "old content" not in result
        assert result.count("new content") == 1

    def test_marker_inside_a_multiline_code_span_is_kept(self, tmp_path: Path):
        example = f"Use ``\n    {MARKER_START}\nexample\n    {MARKER_END}\n`` as a template."
        existing = tmp_path / "notes.md"
        existing.write_text(f"# Notes\n\n{example}\n")
        result = _merge_section(existing, f"{MARKER_START}\nnew content\n{MARKER_END}")
        assert example in result
        assert result.endswith(f"{MARKER_START}\nnew content\n{MARKER_END}\n")

    def test_block_with_a_fenced_snippet_in_a_list_item_is_replaced(self, tmp_path: Path):
        old = f"{MARKER_START}\n## Headroom Learned Context\n\n- ```sh\n  make test\n  ```\n{MARKER_END}"
        existing = tmp_path / "notes.md"
        existing.write_text(f"# Notes\n\n{old}\n")
        result = _merge_section(existing, f"{MARKER_START}\nnew content\n{MARKER_END}")
        assert "make test" not in result
        assert result.count(MARKER_START) == 1

    def test_real_block_after_a_quoted_example_is_replaced(self, tmp_path: Path):
        example = f"```\n{MARKER_START}\nexample\n{MARKER_END}\n```"
        existing = tmp_path / "notes.md"
        existing.write_text(f"{example}\n\n{MARKER_START}\nold content\n{MARKER_END}\n")
        result = _merge_section(existing, f"{MARKER_START}\nnew content\n{MARKER_END}")
        assert example in result
        assert "old content" not in result
        assert result.count("new content") == 1


# =============================================================================
# Claude Code Writer Tests
# =============================================================================


class TestClaudeCodeWriter:
    def test_format_memories(self):
        writer = ClaudeCodeMemoryWriter()
        entries = _make_entries(3)
        formatted = writer.format_memories(entries)

        assert "## Headroom Learned Context" in formatted
        assert "Auto-maintained by Headroom" in formatted
        assert "Test memory entry" in formatted

    def test_export_dry_run(self, tmp_path: Path):
        writer = ClaudeCodeMemoryWriter(
            project_path=tmp_path,
            memory_dir=tmp_path / "memory",
        )
        entries = _make_entries(3)
        result = writer.export(entries, dry_run=True)

        assert result.dry_run is True
        assert result.memories_exported == 3
        assert len(result.files_written) == 1
        assert not (tmp_path / "memory" / "MEMORY.md").exists()

    def test_export_writes_file(self, tmp_path: Path):
        writer = ClaudeCodeMemoryWriter(
            project_path=tmp_path,
            memory_dir=tmp_path / "memory",
        )
        entries = _make_entries(3)
        result = writer.export(entries, dry_run=False)

        assert result.memories_exported == 3
        written = (tmp_path / "memory" / "MEMORY.md").read_text()
        assert MARKER_START in written
        assert MARKER_END in written
        assert "Test memory entry" in written

    def test_budget_limits_output(self, tmp_path: Path):
        writer = ClaudeCodeMemoryWriter(
            project_path=tmp_path,
            memory_dir=tmp_path / "memory",
            token_budget=50,  # Very small budget
        )
        entries = _make_entries(10)
        result = writer.export(entries, dry_run=True)

        assert result.memories_skipped_budget > 0
        assert result.memories_exported < 10

    def test_dedup(self, tmp_path: Path):
        writer = ClaudeCodeMemoryWriter(
            project_path=tmp_path,
            memory_dir=tmp_path / "memory",
        )
        entries = [
            MemoryEntry(content="duplicate content", importance=0.5),
            MemoryEntry(content="duplicate content", importance=0.8),  # Same content
            MemoryEntry(content="unique content", importance=0.6),
        ]
        result = writer.export(entries, dry_run=True)

        assert result.memories_skipped_dedup == 1
        assert result.memories_exported == 2

    def test_export_topics(self, tmp_path: Path):
        writer = ClaudeCodeMemoryWriter(
            project_path=tmp_path,
            memory_dir=tmp_path / "memory",
        )
        entries = _make_entries(6)
        topics = writer.export_topics(entries, dry_run=True)

        # Should produce topic files for categories with 2+ entries
        assert len(topics) > 0
        for filename, content in topics.items():
            assert filename.startswith("headroom_")
            assert "---" in content  # YAML frontmatter

    def test_default_path_encodes_windows_user_with_dot(self):
        writer = ClaudeCodeMemoryWriter(project_path=Path(r"C:\Users\john.doe\work"))

        rendered = str(writer.default_path())
        assert "C--Users-john-doe-work" in rendered
        assert rendered.endswith("MEMORY.md")


# =============================================================================
# Cursor Writer Tests
# =============================================================================


class TestCursorWriter:
    def test_format_memories(self):
        writer = CursorMemoryWriter()
        entries = _make_entries(3)
        formatted = writer.format_memories(entries)
        assert "##" in formatted
        assert "Test memory entry" in formatted

    def test_creates_mdc_with_frontmatter(self, tmp_path: Path):
        writer = CursorMemoryWriter(project_path=tmp_path)
        entries = _make_entries(3)
        writer.export(entries, dry_run=False)

        mdc_path = tmp_path / ".cursor" / "rules" / "headroom-memory.mdc"
        assert mdc_path.exists()
        content = mdc_path.read_text()
        assert "---" in content
        assert "alwaysApply: true" in content
        assert "description:" in content
        assert MARKER_START in content

    def test_updates_existing_mdc(self, tmp_path: Path):
        mdc_dir = tmp_path / ".cursor" / "rules"
        mdc_dir.mkdir(parents=True)
        mdc_file = mdc_dir / "headroom-memory.mdc"
        mdc_file.write_text(
            "---\ndescription: test\nalwaysApply: true\n---\n\n"
            f"# Header\n\n{MARKER_START}\nold stuff\n{MARKER_END}\n"
        )

        writer = CursorMemoryWriter(project_path=tmp_path)
        entries = _make_entries(2)
        writer.export(entries, dry_run=False)

        content = mdc_file.read_text()
        assert "old stuff" not in content
        assert "Test memory entry" in content
        assert "alwaysApply: true" in content  # Preserved


# =============================================================================
# Codex Writer Tests
# =============================================================================


class TestCodexWriter:
    def test_format_memories(self):
        writer = CodexMemoryWriter()
        entries = _make_entries(3)
        formatted = writer.format_memories(entries)
        assert "## Headroom Learned Context" in formatted

    def test_default_path(self, tmp_path: Path):
        writer = CodexMemoryWriter(project_path=tmp_path)
        assert writer.default_path() == tmp_path / "AGENTS.md"

    def test_export(self, tmp_path: Path):
        writer = CodexMemoryWriter(project_path=tmp_path)
        entries = _make_entries(3)
        writer.export(entries, dry_run=False)

        agents_md = tmp_path / "AGENTS.md"
        assert agents_md.exists()
        content = agents_md.read_text()
        assert MARKER_START in content


# =============================================================================
# Generic Writer Tests
# =============================================================================


class TestGenericWriter:
    def test_custom_filename(self, tmp_path: Path):
        writer = GenericMemoryWriter(project_path=tmp_path, filename="GEMINI.md")
        assert writer.default_path() == tmp_path / "GEMINI.md"

    def test_export(self, tmp_path: Path):
        writer = GenericMemoryWriter(project_path=tmp_path)
        entries = _make_entries(3)
        result = writer.export(entries, dry_run=False)

        assert (tmp_path / "HEADROOM_MEMORY.md").exists()
        assert result.memories_exported == 3

    def test_repeated_export_replaces_a_section_with_unclosed_html(self, tmp_path: Path):
        writer = GenericMemoryWriter(project_path=tmp_path)
        example = MemoryEntry(
            content="Build output looks like:\n<pre>\nmake build",
            category="build",
            created_at=time.time(),
        )
        writer.export([example], dry_run=False)
        updated = MemoryEntry(
            content="Build with tox -e build", category="build", created_at=time.time()
        )
        writer.export([updated], dry_run=False)
        text = (tmp_path / "HEADROOM_MEMORY.md").read_text(encoding="utf-8")
        assert text.count(MARKER_START) == 1
        assert "tox -e build" in text
        assert "make build" not in text

    def test_export_leaves_a_file_whose_open_code_fence_would_hide_the_section(
        self, tmp_path: Path
    ):
        target = tmp_path / "HEADROOM_MEMORY.md"
        original = "Build example:\n```sh\nmake\n"
        target.write_text(original, encoding="utf-8")
        writer = GenericMemoryWriter(project_path=tmp_path)
        for content in ("Build with make all", "Build with tox -e build"):
            entry = MemoryEntry(content=content, category="build", created_at=time.time())
            result = writer.export([entry], dry_run=False)
            assert result.files_written == []
            assert result.memories_exported == 0
            assert len(result.warnings) == 1
            assert str(target) in result.warnings[0]
        assert target.read_text(encoding="utf-8") == original

    def test_repeated_export_replaces_a_section_with_an_unclosed_code_example(self, tmp_path: Path):
        writer = GenericMemoryWriter(project_path=tmp_path)
        example = MemoryEntry(
            content="Build with:\n```sh\nmake build", category="build", created_at=time.time()
        )
        writer.export([example], dry_run=False)
        updated = MemoryEntry(
            content="Build with tox -e build", category="build", created_at=time.time()
        )
        writer.export([updated], dry_run=False)
        text = (tmp_path / "HEADROOM_MEMORY.md").read_text(encoding="utf-8")
        assert text.count(MARKER_START) == 1
        assert "tox -e build" in text
        assert "make build" not in text


# =============================================================================
# LF newline contract (#3698)
# =============================================================================


@pytest.mark.windows_newline
class TestNewlineContract:
    """Every memory write pins ``newline="\n"`` — see #3698.

    These files overlap with the learn writers (``CLAUDE.md``, ``AGENTS.md``,
    ``MEMORY.md``), so an unpinned write here flips a file the learn writers
    just wrote as LF back to CRLF on Windows, producing spurious whole-file
    diffs in any repo that commits them.

    Asserted at the call, not the artifact: ``TextIOWrapper`` picks its
    translation target at C-compile time (``#ifdef MS_WINDOWS``), so on POSIX
    an unpinned write is indistinguishable from a pinned one on disk.
    """

    @staticmethod
    def _spy(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Path, str | None]]:
        calls: list[tuple[Path, str | None]] = []
        original = Path.write_text

        def spy(self, data, encoding=None, errors=None, newline=None):
            calls.append((self, newline))
            return original(self, data, encoding=encoding, errors=errors, newline=newline)

        monkeypatch.setattr(Path, "write_text", spy)
        return calls

    @staticmethod
    def _assert_all_lf(calls: list[tuple[Path, str | None]]) -> None:
        assert calls, "no writes captured — this test no longer drives the writers"
        unpinned = sorted(str(path) for path, newline in calls if newline != "\n")
        assert not unpinned, f"memory writers wrote without newline='\\n': {unpinned}"

    def test_memory_writers_pin_lf(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        """base.py, cursor_writer.py and claude_writer.py write sites."""
        entries = _make_entries(6)
        calls = self._spy(monkeypatch)

        # base.MemoryWriter.export — shared by the codex/generic writers.
        CodexMemoryWriter(project_path=tmp_path).export(entries, dry_run=False)
        GenericMemoryWriter(project_path=tmp_path).export(entries, dry_run=False)
        # cursor_writer.export overrides base.export with its own write.
        CursorMemoryWriter(project_path=tmp_path).export(entries, dry_run=False)
        # claude_writer.export_topics writes per-category topic files.
        claude = ClaudeCodeMemoryWriter(project_path=tmp_path, memory_dir=tmp_path / "memory")
        claude.export(entries, dry_run=False)
        claude.export_topics(entries, dry_run=False)

        self._assert_all_lf(calls)
        names = {path.name for path, _ in calls}
        assert {"AGENTS.md", "HEADROOM_MEMORY.md", "headroom-memory.mdc", "MEMORY.md"} <= names
        assert any(name.startswith("headroom_") for name in names), names

    def test_bridge_writes_pin_lf(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        """bridge.py write sites: markdown export, markdown append, sync state."""
        from headroom.memory.bridge import MemoryBridge
        from headroom.memory.bridge_config import BridgeConfig

        memories = [
            SimpleNamespace(
                content="use uv, not pip",
                metadata={"topic": "Environment"},
                entity_refs=[],
                importance=0.8,
                created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            )
        ]

        async def get_user_memories(user_id, limit=200):
            return list(memories)

        config = BridgeConfig(sync_state_path=tmp_path / "state" / "bridge_state.json")
        bridge = MemoryBridge(
            config=config, backend=SimpleNamespace(get_user_memories=get_user_memories)
        )

        target = tmp_path / "CLAUDE.md"
        target.write_text("# Notes\n\n## Environment\n- existing\n", encoding="utf-8")

        calls = self._spy(monkeypatch)

        # export_to_markdown covers the export write *and* the sync-state write.
        asyncio.run(bridge.export_to_markdown(path=tmp_path / "export" / "MEMORY.md"))
        asyncio.run(bridge._append_to_markdown(target, memories))

        self._assert_all_lf(calls)
        assert {path.name for path, _ in calls} == {
            "MEMORY.md",  # export_to_markdown
            "bridge_state.json",  # _save_sync_state
            "CLAUDE.md",  # _append_to_markdown
        }
