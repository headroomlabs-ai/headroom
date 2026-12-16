"""Sibling checkouts that Claude Code maps to one project folder (my-app and my_app).

Claude Code folds every non-alphanumeric character to ``-``, so both checkouts
share ``~/.claude/projects/<...>-my-app``. Automatic reads and writes must skip
that folder for the project it does not belong to, in both directions.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from headroom.memory.sync import sync_export, sync_import
from headroom.memory.sync_adapters.claude_code import (
    ClaudeCodeAdapter,
    claude_project_conflict,
    encode_claude_project_path,
)
from headroom.memory.writers.base import MemoryEntry
from headroom.memory.writers.claude_writer import ClaudeCodeMemoryWriter
from tests.test_memory_sync import FakeBackend


@pytest.fixture
def siblings(tmp_path: Path) -> tuple[Path, Path]:
    dash, underscore = tmp_path / "work" / "my-app", tmp_path / "work" / "my_app"
    dash.mkdir(parents=True)
    underscore.mkdir(parents=True)
    assert encode_claude_project_path(dash) == encode_claude_project_path(underscore)
    return dash, underscore


def _project_dir(home: Path, project: Path) -> Path:
    return home / ".claude" / "projects" / encode_claude_project_path(project)


def _session(project_dir: Path, cwd: Path) -> None:
    project_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "session.jsonl").write_text(
        json.dumps({"type": "user", "cwd": str(cwd)}) + "\n", encoding="utf-8"
    )


def _note(memory_dir: Path, name: str, body: str) -> None:
    memory_dir.mkdir(parents=True, exist_ok=True)
    (memory_dir / f"{name}.md").write_text(
        f"---\nname: {name}\ndescription: {name}\ntype: project\n---\n\n{body}\n", encoding="utf-8"
    )


def _entries(project: str) -> list[MemoryEntry]:
    return [
        MemoryEntry(content=f"{project} build step {i}", category="build", created_at=time.time())
        for i in range(2)
    ]


class TestSyncSkipsAnotherProjectsFolder:
    @pytest.mark.asyncio
    async def test_import_and_export_do_not_cross_projects(self, tmp_path, siblings):
        dash, underscore = siblings
        project_dir = _project_dir(tmp_path, dash)
        memory_dir = project_dir / "memory"
        _session(project_dir, dash)
        _note(memory_dir, "release", "my-app releases from the release branch")

        other_store = FakeBackend()
        other_store.add_memory("my_app deploys with make ship", user_id="u")
        other = ClaudeCodeAdapter(memory_dir, project_path=underscore)

        # my-app -> my_app: nothing is imported into my_app's store.
        assert await sync_import(other_store, other, "u") == 0
        assert [m.content for m in await other_store.get_user_memories("u")] == [
            "my_app deploys with make ship"
        ]
        # my_app -> my-app: nothing of my_app's is written into my-app's folder.
        assert await sync_export(other_store, other, "u") == 0
        assert sorted(p.name for p in memory_dir.glob("*.md")) == ["release.md"]

        # The owner still syncs normally.
        own_store = FakeBackend()
        owner = ClaudeCodeAdapter(memory_dir, project_path=dash)
        assert await sync_import(own_store, owner, "u") == 1

    @pytest.mark.asyncio
    async def test_folder_claimed_by_an_earlier_sync_is_skipped(self, tmp_path, siblings):
        dash, underscore = siblings
        memory_dir = _project_dir(tmp_path, dash) / "memory"
        first = FakeBackend()
        first.add_memory("my-app uses pnpm", user_id="u")
        assert await sync_export(first, ClaudeCodeAdapter(memory_dir, project_path=dash), "u") == 1

        second = FakeBackend()
        second.add_memory("my_app uses poetry", user_id="u")
        adapter = ClaudeCodeAdapter(memory_dir, project_path=underscore)
        assert await sync_export(second, adapter, "u") == 0
        assert await sync_import(second, adapter, "u") == 0
        written = "".join(p.read_text(encoding="utf-8") for p in memory_dir.glob("headroom_*.md"))
        assert "my-app uses pnpm" in written and "poetry" not in written

    def test_sessions_started_inside_the_project_belong_to_it(self, tmp_path, siblings):
        dash, _ = siblings
        project_dir = _project_dir(tmp_path, dash)
        (dash / "pkg").mkdir()
        _session(project_dir, dash / "pkg")
        assert claude_project_conflict(dash, project_dir / "memory") is None


class TestWriterSkipsAnotherProjectsFolder:
    def test_second_sibling_does_not_overwrite_the_first(self, tmp_path, siblings, monkeypatch):
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        dash, underscore = siblings
        memory_dir = _project_dir(tmp_path, dash) / "memory"

        first = ClaudeCodeMemoryWriter(project_path=dash)
        first.export(_entries("my-app"), dry_run=False)
        first.export_topics(_entries("my-app"), dry_run=False)
        before = {p.name: p.read_text(encoding="utf-8") for p in memory_dir.glob("*.md")}
        assert "my-app build step 0" in before["MEMORY.md"]
        assert "my-app build step 0" in before["headroom_build.md"]

        second = ClaudeCodeMemoryWriter(project_path=underscore)
        result = second.export(_entries("my_app"), dry_run=False)
        topics = second.export_topics(_entries("my_app"), dry_run=False)

        assert result.files_written == [] and topics == {}
        after = {p.name: p.read_text(encoding="utf-8") for p in memory_dir.glob("*.md")}
        assert after == before

    def test_explicit_memory_dir_is_not_checked(self, tmp_path, siblings):
        dash, underscore = siblings
        memory_dir = tmp_path / "chosen"
        _session(memory_dir.parent, dash)
        writer = ClaudeCodeMemoryWriter(project_path=underscore, memory_dir=memory_dir)
        assert writer.export(_entries("my_app"), dry_run=False).files_written
