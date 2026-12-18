"""Sibling checkouts that Claude Code maps to one project folder (my-app and my_app).

Claude Code folds every non-alphanumeric character to ``-``, so both checkouts
share ``~/.claude/projects/<...>-my-app``. Automatic reads and writes must skip
that folder for the project it does not belong to, in both directions.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import errno
import json
import os
import sys
import time
from pathlib import Path

import pytest

import headroom.memory.sync_adapters.claude_code as claude_code
from headroom.memory.sync import sync, sync_export, sync_import
from headroom.memory.sync_adapters.claude_code import (
    PROJECT_IDENTITY_FILE,
    ClaudeCodeAdapter,
    acquire_claude_project,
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


class TestFoldersWithoutKnownOwner:
    @pytest.mark.asyncio
    async def test_folder_written_before_ownership_was_recorded_is_skipped(
        self, tmp_path, siblings, monkeypatch
    ):
        # An older Headroom exported my-app's notes: files, but no sessions and no owner record.
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        dash, underscore = siblings
        memory_dir = _project_dir(tmp_path, dash) / "memory"
        _note(memory_dir, "headroom_build", "my-app builds with make release")
        (memory_dir / "MEMORY.md").write_text("# Memory\n- my-app note\n", encoding="utf-8")
        before = {p.name: p.read_text(encoding="utf-8") for p in memory_dir.glob("*.md")}

        store = FakeBackend()
        store.add_memory("my_app builds with tox", user_id="u")
        adapter = ClaudeCodeAdapter(memory_dir, project_path=underscore)
        assert await sync_import(store, adapter, "u") == 0
        assert await sync_export(store, adapter, "u") == 0
        writer = ClaudeCodeMemoryWriter(project_path=underscore)
        assert writer.export(_entries("my_app"), dry_run=False).files_written == []
        assert writer.export_topics(_entries("my_app"), dry_run=False) == {}

        assert {p.name: p.read_text(encoding="utf-8") for p in memory_dir.glob("*.md")} == before
        assert [m.content for m in await store.get_user_memories("u")] == ["my_app builds with tox"]

    def test_empty_folder_is_claimed_on_first_use(self, tmp_path, siblings):
        dash, underscore = siblings
        memory_dir = _project_dir(tmp_path, dash) / "memory"
        assert acquire_claude_project(dash, memory_dir) is None
        assert (memory_dir / PROJECT_IDENTITY_FILE).read_text(encoding="utf-8").strip() == str(dash)
        assert acquire_claude_project(underscore, memory_dir) is not None


class TestSkippedSyncIsNotCachedAsCurrent:
    @pytest.mark.asyncio
    async def test_sync_runs_again_once_ownership_is_corrected(self, tmp_path, siblings):
        dash, _ = siblings
        memory_dir = _project_dir(tmp_path, dash) / "memory"
        _note(memory_dir, "release", "my-app releases from the release branch")
        (memory_dir / PROJECT_IDENTITY_FILE).write_text(str(tmp_path / "elsewhere") + "\n")
        state = tmp_path / "state.json"
        store = FakeBackend()
        adapter = ClaudeCodeAdapter(memory_dir, project_path=dash)

        assert (await sync(store, adapter, "u", state_path=state)).imported == 0
        (memory_dir / PROJECT_IDENTITY_FILE).write_text(str(dash) + "\n")
        assert (await sync(store, adapter, "u", state_path=state)).imported == 1


class TestInterleavedFirstUse:
    def test_losing_checkout_cannot_write_or_read_the_winners_notes(
        self, tmp_path, siblings, monkeypatch
    ):
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        dash, underscore = siblings
        memory_dir = _project_dir(tmp_path, dash) / "memory"
        deploy = [
            MemoryEntry(
                content=f"my_app deploy step {i}", category="deploy", created_at=time.time()
            )
            for i in range(2)
        ]

        # my_app passes the ownership check of an empty folder, then pauses before it claims and
        # writes; meanwhile my-app exports two build entries.
        real_link = claude_code.os.link
        paused: list[str] = []

        def pause_my_app(src, dst):
            if not paused and str(underscore) in Path(src).read_text(encoding="utf-8"):
                paused.append("my_app")
                claude_code.os.link = real_link
                rival = ClaudeCodeMemoryWriter(project_path=dash)
                assert rival.export(_entries("my-app"), dry_run=False).files_written
                assert rival.export_topics(_entries("my-app"), dry_run=False)
            return real_link(src, dst)

        monkeypatch.setattr(claude_code.os, "link", pause_my_app)
        late = ClaudeCodeMemoryWriter(project_path=underscore)
        assert late.export_topics(deploy, dry_run=False) == {}
        assert late.export(deploy, dry_run=False).files_written == []
        assert paused == ["my_app"]

        assert not (memory_dir / "headroom_deploy.md").exists()
        assert "my_app" not in (memory_dir / "MEMORY.md").read_text(encoding="utf-8")
        assert (
            asyncio.run(ClaudeCodeAdapter(memory_dir, project_path=underscore).read_memories())
            == []
        )
        mine = asyncio.run(ClaudeCodeAdapter(memory_dir, project_path=dash).read_memories())
        assert {m.source_file for m in mine} == {"headroom_build.md"}

    def test_second_claim_on_a_race_sees_the_winner(self, tmp_path, siblings, monkeypatch):
        dash, underscore = siblings
        memory_dir = _project_dir(tmp_path, dash) / "memory"
        real_link = claude_code.os.link

        def rival_claims_first(src, dst):
            # Both passed the check; the rival's record lands first.
            Path(dst).write_text(str(dash) + "\n", encoding="utf-8")
            return real_link(src, dst)

        monkeypatch.setattr(claude_code.os, "link", rival_claims_first)
        assert acquire_claude_project(underscore, memory_dir) is not None
        assert (memory_dir / PROJECT_IDENTITY_FILE).read_text(encoding="utf-8").strip() == str(dash)
        assert not list(memory_dir.glob(f"{PROJECT_IDENTITY_FILE}.*"))


class TestReadRacesAndVolumes:
    @pytest.mark.asyncio
    async def test_notes_written_by_a_rival_during_the_read_are_discarded(
        self, tmp_path, siblings, monkeypatch
    ):
        dash, underscore = siblings
        memory_dir = _project_dir(tmp_path, dash) / "memory"
        memory_dir.mkdir(parents=True)
        real_glob = Path.glob
        rival_wrote: list[bool] = []

        def glob_after_rival(self, pattern):
            # Pause the reader at its Markdown glob, after its initial ownership check passed.
            in_read = sys._getframe(1).f_code.co_name == "read_memories"
            if self == memory_dir and in_read and not rival_wrote:
                rival_wrote.append(True)
                rival = ClaudeCodeAdapter(memory_dir, project_path=dash)
                note = {"content": "my-app note", "headroom_id": "1", "content_hash": "h"}
                # The rival runs in its own thread and event loop, as a second process would.
                with concurrent.futures.ThreadPoolExecutor(1) as pool:
                    assert pool.submit(asyncio.run, rival.write_memories([note])).result() == 1
            return real_glob(self, pattern)

        monkeypatch.setattr(Path, "glob", glob_after_rival)
        store = FakeBackend()
        reader = ClaudeCodeAdapter(memory_dir, project_path=underscore)
        assert await sync_import(store, reader, "u") == 0
        assert rival_wrote == [True]
        assert await store.get_user_memories("u") == []

    def test_without_hard_links_nothing_is_written_even_after_session_turnover(
        self, tmp_path, siblings, monkeypatch
    ):
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        dash, underscore = siblings
        project_dir = _project_dir(tmp_path, dash)
        memory_dir = project_dir / "memory"

        def no_links(src, dst):
            raise OSError(errno.EOPNOTSUPP, "Operation not supported")

        monkeypatch.setattr(claude_code.os, "link", no_links)
        _session(project_dir, dash)
        store = FakeBackend()
        store.add_memory("my-app release note", user_id="u")
        assert (
            asyncio.run(sync_export(store, ClaudeCodeAdapter(memory_dir, project_path=dash), "u"))
            == 0
        )
        writer = ClaudeCodeMemoryWriter(project_path=dash)
        assert writer.export(_entries("my-app"), dry_run=False).files_written == []
        assert writer.export_topics(_entries("my-app"), dry_run=False) == {}
        assert not memory_dir.exists() or not list(memory_dir.iterdir())

    def test_interrupted_claim_leaves_no_record_and_a_retry_succeeds(self, tmp_path, siblings):
        dash, underscore = siblings
        memory_dir = _project_dir(tmp_path, dash) / "memory"
        memory_dir.mkdir(parents=True)
        # A process that died before publishing leaves only its private file.
        (memory_dir / f"{PROJECT_IDENTITY_FILE}.4242.dead").write_bytes(
            f"{underscore}"[:-2].encode()
        )
        store = FakeBackend()
        store.add_memory("my-app uses pnpm", user_id="u")
        adapter = ClaudeCodeAdapter(memory_dir, project_path=dash)
        assert asyncio.run(sync_export(store, adapter, "u")) == 1
        assert acquire_claude_project(underscore, memory_dir) is not None

    @pytest.mark.parametrize("raw", [b"", b"/work/my-app", "/work/caf\u00e9\n".encode()[:-2]])
    def test_incomplete_record_is_a_conflict_not_a_crash(self, tmp_path, siblings, raw):
        dash, _ = siblings
        memory_dir = _project_dir(tmp_path, dash) / "memory"
        memory_dir.mkdir(parents=True)
        (memory_dir / PROJECT_IDENTITY_FILE).write_bytes(raw)
        assert "not a complete owner record" in (claude_project_conflict(dash, memory_dir) or "")
        assert acquire_claude_project(dash, memory_dir) is not None
        assert (memory_dir / PROJECT_IDENTITY_FILE).read_bytes() == raw

    def test_recorded_path_keeps_trailing_spaces(self, tmp_path):
        spaced = tmp_path / "proj "
        memory_dir = tmp_path / "claude" / "memory"
        assert acquire_claude_project(spaced, memory_dir) is None
        assert claude_project_conflict(spaced, memory_dir) is None
        assert claude_project_conflict(tmp_path / "proj", memory_dir) is not None

    def test_unreadable_record_is_a_conflict(self, tmp_path, siblings, monkeypatch):
        dash, underscore = siblings
        memory_dir = _project_dir(tmp_path, dash) / "memory"
        assert acquire_claude_project(dash, memory_dir) is None
        _note(memory_dir, "release", "my-app release note")
        _session(memory_dir.parent, underscore)
        marker = memory_dir / PROJECT_IDENTITY_FILE
        real_read_bytes = Path.read_bytes

        def unreadable(self):
            if self == marker:
                raise PermissionError(errno.EACCES, "Permission denied")
            return real_read_bytes(self)

        monkeypatch.setattr(Path, "read_bytes", unreadable)
        assert "cannot read the owner record" in (
            claude_project_conflict(underscore, memory_dir) or ""
        )
        store = FakeBackend()
        store.add_memory("my_app note", user_id="u")
        adapter = ClaudeCodeAdapter(memory_dir, project_path=underscore)
        assert asyncio.run(sync_import(store, adapter, "u")) == 0
        assert asyncio.run(sync_export(store, adapter, "u")) == 0


class TestSessionEvidenceAndRetries:
    @pytest.mark.asyncio
    async def test_unreadable_session_makes_the_owner_unknown(
        self, tmp_path, siblings, monkeypatch
    ):
        dash, underscore = siblings
        project_dir = _project_dir(tmp_path, dash)
        memory_dir = project_dir / "memory"
        _note(memory_dir, "release", "my-app release note")
        (project_dir / "my-app.jsonl").write_text(json.dumps({"cwd": str(dash)}) + "\n")
        (project_dir / "my_app.jsonl").write_text(json.dumps({"cwd": str(underscore)}) + "\n")
        before = {p.name: p.read_bytes() for p in memory_dir.iterdir()}
        real_open = open

        def deny_my_app_session(path, *args, **kwargs):
            if Path(path).name == "my-app.jsonl":
                raise PermissionError(errno.EACCES, "Permission denied")
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr("builtins.open", deny_my_app_session)
        store = FakeBackend()
        store.add_memory("my_app note", user_id="u")
        adapter = ClaudeCodeAdapter(memory_dir, project_path=underscore)
        assert await sync_import(store, adapter, "u") == 0
        assert await sync_export(store, adapter, "u") == 0
        assert [m.content for m in await store.get_user_memories("u")] == ["my_app note"]
        assert {p.name: p.read_bytes() for p in memory_dir.iterdir()} == before

    @pytest.mark.asyncio
    async def test_ordinary_retry_after_a_failed_claim(self, tmp_path, siblings, monkeypatch):
        dash, _ = siblings
        memory_dir = _project_dir(tmp_path, dash) / "memory"
        state = tmp_path / "state.json"
        store = FakeBackend()
        store.add_memory("my-app pending note", user_id="u")
        real_link = claude_code.os.link

        def refuse_once(src, dst):
            monkeypatch.setattr(claude_code.os, "link", real_link)
            raise OSError(errno.EOPNOTSUPP, "Operation not supported")

        monkeypatch.setattr(claude_code.os, "link", refuse_once)
        adapter = ClaudeCodeAdapter(memory_dir, project_path=dash)
        assert (await sync(store, adapter, "u", state_path=state)).exported == 0
        assert (await sync(store, adapter, "u", state_path=state)).exported == 1

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        sys.platform == "win32" or getattr(os, "geteuid", lambda: 0)() == 0,
        reason="needs POSIX permissions enforced for a non-root user",
    )
    async def test_unlistable_memory_folder_makes_the_owner_unknown(self, tmp_path, siblings):
        dash, underscore = siblings
        memory_dir = _project_dir(tmp_path, dash) / "memory"
        _note(memory_dir, "release", "my-app release note")
        store = FakeBackend()
        store.add_memory("my_app pending note", user_id="u")
        adapter = ClaudeCodeAdapter(memory_dir, project_path=underscore)
        memory_dir.chmod(0o300)
        try:
            assert await sync_export(store, adapter, "u") == 0
            assert await sync_import(store, adapter, "u") == 0
        finally:
            memory_dir.chmod(0o700)
        assert sorted(p.name for p in memory_dir.iterdir()) == ["release.md"]
        assert [m.content for m in await store.get_user_memories("u")] == ["my_app pending note"]
        # Once the folder can be listed again, the unclaimed notes keep it skipped.
        assert await sync_import(store, adapter, "u") == 0

    @pytest.mark.asyncio
    async def test_first_retry_after_the_conflict_is_corrected_runs(self, tmp_path, siblings):
        dash, _ = siblings
        memory_dir = _project_dir(tmp_path, dash) / "memory"
        memory_dir.mkdir(parents=True)
        marker = memory_dir / PROJECT_IDENTITY_FILE
        marker.write_text(str(tmp_path / "elsewhere") + "\n")
        state = tmp_path / "state.json"
        store = FakeBackend()
        store.add_memory("my-app pending note", user_id="u")
        adapter = ClaudeCodeAdapter(memory_dir, project_path=dash)

        assert (await sync(store, adapter, "u", state_path=state)).exported == 0
        marker.write_text(str(dash) + "\n")
        assert (await sync(store, adapter, "u", state_path=state)).exported == 1


class TestUnmarkedEvidence:
    @pytest.mark.asyncio
    async def test_unmarked_headroom_export_is_ambiguous_despite_a_matching_session(
        self, tmp_path, siblings
    ):
        dash, underscore = siblings
        project_dir = _project_dir(tmp_path, dash)
        memory_dir = project_dir / "memory"
        release = {"category": "project", "headroom_id": "mem_0001", "source_agent": "headroom"}
        # Written by an earlier Headroom for my-app: no owner record.
        assert (
            await ClaudeCodeAdapter(memory_dir).write_memories(
                [{"content": "Release\nold", **release}]
            )
            == 1
        )
        _session(project_dir, underscore)
        before = {p.name: p.read_bytes() for p in memory_dir.iterdir()}

        adapter = ClaudeCodeAdapter(memory_dir, project_path=underscore)
        assert await adapter.read_memories() == []
        assert await adapter.write_memories([{"content": "Release\nnew", **release}]) == 0
        assert {p.name: p.read_bytes() for p in memory_dir.iterdir()} == before
        assert not (memory_dir / PROJECT_IDENTITY_FILE).exists()

    @pytest.mark.asyncio
    async def test_native_claude_notes_still_import_with_a_matching_session(
        self, tmp_path, siblings
    ):
        _, underscore = siblings
        project_dir = _project_dir(tmp_path, underscore)
        _note(project_dir / "memory", "release", "my_app releases from main")
        _session(project_dir, underscore)
        adapter = ClaudeCodeAdapter(project_dir / "memory", project_path=underscore)
        assert [m.content for m in await adapter.read_memories()] == ["my_app releases from main"]

    @pytest.mark.asyncio
    async def test_mixed_case_transcript_is_ownership_evidence(self, tmp_path, siblings):
        dash, underscore = siblings
        project_dir = _project_dir(tmp_path, dash)
        memory_dir = project_dir / "memory"
        _note(memory_dir, "release", "my-app release note")
        (project_dir / "a.JSONL").write_text(json.dumps({"cwd": str(dash)}) + "\n")
        (project_dir / "b.jsonl").write_text(json.dumps({"cwd": str(underscore)}) + "\n")
        adapter = ClaudeCodeAdapter(memory_dir, project_path=underscore)
        assert await adapter.read_memories() == []
        assert await adapter.write_memories([{"content": "my_app note"}]) == 0
        assert sorted(p.name for p in memory_dir.iterdir()) == ["release.md"]

    def test_upper_case_note_counts_as_an_unowned_memory_file(self, tmp_path, siblings):
        dash, underscore = siblings
        memory_dir = _project_dir(tmp_path, dash) / "memory"
        memory_dir.mkdir(parents=True)
        (memory_dir / "Release.MD").write_text("---\nname: release\n---\n\nmy-app release\n")
        assert claude_project_conflict(underscore, memory_dir) is not None
        assert acquire_claude_project(underscore, memory_dir) is not None
        assert not (memory_dir / PROJECT_IDENTITY_FILE).exists()


class TestUnmarkedWriterExports:
    """Files main's ClaudeCodeMemoryWriter exported for my-app, in an unrecorded folder whose
    only session names my_app."""

    def _export(self, tmp_path, dash, underscore, which):
        project_dir = _project_dir(tmp_path, dash)
        memory_dir = project_dir / "memory"
        legacy = ClaudeCodeMemoryWriter(project_path=dash, memory_dir=memory_dir)
        if "index" in which:
            legacy.export(_entries("my-app"), dry_run=False)
        if "topic" in which:
            legacy.export_topics(_entries("my-app"), dry_run=False)
        assert not (memory_dir / PROJECT_IDENTITY_FILE).exists()
        _session(project_dir, underscore)
        return memory_dir

    @pytest.mark.asyncio
    @pytest.mark.parametrize("which", [("index",), ("topic",), ("index", "topic")])
    async def test_is_not_imported_claimed_or_overwritten(
        self, tmp_path, siblings, monkeypatch, which
    ):
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        dash, underscore = siblings
        memory_dir = self._export(tmp_path, dash, underscore, which)
        before = {p.name: p.read_bytes() for p in memory_dir.iterdir()}

        store = FakeBackend()
        store.add_memory("my_app builds with tox", user_id="u")
        adapter = ClaudeCodeAdapter(memory_dir, project_path=underscore)
        assert await sync_import(store, adapter, "u") == 0
        assert await sync_export(store, adapter, "u") == 0
        writer = ClaudeCodeMemoryWriter(project_path=underscore)
        assert writer.export(_entries("my_app"), dry_run=False).files_written == []
        assert writer.export_topics(_entries("my_app"), dry_run=False) == {}

        assert {p.name: p.read_bytes() for p in memory_dir.iterdir()} == before
        assert [m.content for m in await store.get_user_memories("u")] == ["my_app builds with tox"]

    def test_writer_block_marker_matches_the_writer(self):
        from headroom.memory.writers.base import MARKER_START

        assert claude_code._WRITER_BLOCK_START == MARKER_START

    @pytest.mark.asyncio
    async def test_adapter_index_left_without_its_note_is_not_claimed(self, tmp_path, siblings):
        dash, underscore = siblings
        project_dir = _project_dir(tmp_path, dash)
        memory_dir = project_dir / "memory"
        release = {"category": "project", "headroom_id": "mem_0001", "source_agent": "headroom"}
        assert (
            await ClaudeCodeAdapter(memory_dir).write_memories(
                [{"content": "Release\nmy-app deploys with make ship", **release}]
            )
            == 1
        )
        for note in memory_dir.glob("*.md"):
            if note.name != "MEMORY.md":
                note.unlink()
        _session(project_dir, underscore)
        index = (memory_dir / "MEMORY.md").read_bytes()

        adapter = ClaudeCodeAdapter(memory_dir, project_path=underscore)
        build = {"category": "build", "headroom_id": "mem_0002", "source_agent": "headroom"}
        assert (
            await adapter.write_memories([{"content": "Build\nmy_app builds with tox", **build}])
            == 0
        )
        assert not (memory_dir / PROJECT_IDENTITY_FILE).exists()
        assert sorted(p.name for p in memory_dir.iterdir()) == ["MEMORY.md"]
        assert (memory_dir / "MEMORY.md").read_bytes() == index

    @pytest.mark.asyncio
    async def test_native_notes_resembling_exports_still_import(self, tmp_path, siblings):
        _, underscore = siblings
        project_dir = _project_dir(tmp_path, underscore)
        memory_dir = project_dir / "memory"
        memory_dir.mkdir(parents=True)
        (memory_dir / "build_notes.md").write_text(
            "---\nname: headroom-build\ndescription: build notes\ntype: project\n---\n\n"
            "my_app builds with tox\n",
            encoding="utf-8",
        )
        _note(memory_dir, "markers", "Headroom wraps its block in <!-- headroom:memory:start -->")
        _session(project_dir, underscore)
        adapter = ClaudeCodeAdapter(memory_dir, project_path=underscore)
        assert sorted(m.content for m in await adapter.read_memories()) == [
            "Headroom wraps its block in <!-- headroom:memory:start -->",
            "my_app builds with tox",
        ]


class TestExportThatWritesNothing:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("how", ["topics_below_threshold", "index_over_budget"])
    async def test_does_not_claim_the_folder(self, tmp_path, siblings, monkeypatch, how):
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        dash, underscore = siblings
        memory_dir = _project_dir(tmp_path, dash) / "memory"
        entry = [
            MemoryEntry(content="my-app builds with make", category="build", created_at=time.time())
        ]
        if how == "topics_below_threshold":
            assert (
                ClaudeCodeMemoryWriter(project_path=dash).export_topics(entry, dry_run=False) == {}
            )
        else:
            result = ClaudeCodeMemoryWriter(project_path=dash, token_budget=1).export(
                entry, dry_run=False
            )
            assert result.files_written == []
        assert not (memory_dir / PROJECT_IDENTITY_FILE).exists()

        _session(memory_dir.parent, underscore)
        _note(memory_dir, "release", "my_app releases from main")
        adapter = ClaudeCodeAdapter(memory_dir, project_path=underscore)
        assert [m.content for m in await adapter.read_memories()] == ["my_app releases from main"]


class TestConflictingIndexIsNotReadByTheExportPreview:
    @pytest.mark.parametrize("index", ["unreadable", "invalid_utf8"])
    def test_is_skipped_without_an_exception_or_changes(
        self, tmp_path, siblings, monkeypatch, index
    ):
        if index == "unreadable" and (not hasattr(os, "geteuid") or os.geteuid() == 0):
            pytest.skip("needs a non-root POSIX user for an unreadable file")
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        dash, underscore = siblings
        memory_dir = _project_dir(tmp_path, dash) / "memory"
        memory_dir.mkdir(parents=True)
        (memory_dir / PROJECT_IDENTITY_FILE).write_text(f"{dash}\n", encoding="utf-8")
        memory_md = memory_dir / "MEMORY.md"
        memory_md.write_bytes(
            b"# my-app notes\n" if index == "unreadable" else b"# my-app notes \xff\xfe\n"
        )
        before = {p.name: p.stat().st_size for p in memory_dir.iterdir()}
        if index == "unreadable":
            memory_md.chmod(0)
        try:
            result = ClaudeCodeMemoryWriter(project_path=underscore).export(
                _entries("my_app"), dry_run=False
            )
        finally:
            memory_md.chmod(0o644)
        assert result.files_written == []
        assert {p.name: p.stat().st_size for p in memory_dir.iterdir()} == before
        assert (memory_dir / PROJECT_IDENTITY_FILE).read_text(encoding="utf-8") == f"{dash}\n"


class TestMarkersQuotedInCodeBlocks:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "example",
        [
            "```markdown\n## Headroom Shared Memory\n<!-- headroom:memory:start -->\n```",
            "~~~\n## Headroom Shared Memory\n~~~",
            "    ## Headroom Shared Memory\n    <!-- headroom:memory:start -->",
        ],
        ids=["backtick_fence", "tilde_fence", "indented"],
    )
    async def test_native_index_quoting_the_markers_does_not_block_sync(
        self, tmp_path, siblings, example
    ):
        _, underscore = siblings
        project_dir = _project_dir(tmp_path, underscore)
        memory_dir = project_dir / "memory"
        memory_dir.mkdir(parents=True)
        (memory_dir / "MEMORY.md").write_text(
            f"# Notes\n\nHeadroom's index looks like this:\n\n{example}\n\n- [build](build.md)\n",
            encoding="utf-8",
        )
        _note(memory_dir, "build", "my_app builds with tox")
        _session(project_dir, underscore)
        assert claude_project_conflict(underscore, memory_dir) is None
        adapter = ClaudeCodeAdapter(memory_dir, project_path=underscore)
        assert [m.content for m in await adapter.read_memories()] == ["my_app builds with tox"]

    def test_heading_after_a_closed_fence_still_marks_an_export(self, tmp_path, siblings):
        _, underscore = siblings
        project_dir = _project_dir(tmp_path, underscore)
        memory_dir = project_dir / "memory"
        memory_dir.mkdir(parents=True)
        (memory_dir / "MEMORY.md").write_text(
            "```\nexample\n```\n\n## Headroom Shared Memory\n\n- [Release](release.md)\n",
            encoding="utf-8",
        )
        _session(project_dir, underscore)
        assert claude_project_conflict(underscore, memory_dir) is not None

    def test_writer_export_keeps_a_fenced_managed_block_example(
        self, tmp_path, siblings, monkeypatch
    ):
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        _, underscore = siblings
        project_dir = _project_dir(tmp_path, underscore)
        memory_dir = project_dir / "memory"
        memory_dir.mkdir(parents=True)
        example = "```markdown\n<!-- headroom:memory:start -->\nexample\n<!-- headroom:memory:end -->\n```"
        (memory_dir / "MEMORY.md").write_text(f"# Notes\n\n{example}\n", encoding="utf-8")
        _session(project_dir, underscore)
        result = ClaudeCodeMemoryWriter(project_path=underscore).export(
            _entries("my_app"), dry_run=False
        )
        assert result.files_written
        text = (memory_dir / "MEMORY.md").read_text(encoding="utf-8")
        assert example in text
        assert "my_app build step 0" in text.split(example)[1]

    @pytest.mark.asyncio
    async def test_adapter_index_link_goes_outside_a_fenced_heading_example(
        self, tmp_path, siblings
    ):
        _, underscore = siblings
        project_dir = _project_dir(tmp_path, underscore)
        memory_dir = project_dir / "memory"
        memory_dir.mkdir(parents=True)
        example = "```markdown\n## Headroom Shared Memory\n- [Example](example.md)\n```"
        (memory_dir / "MEMORY.md").write_text(
            f"# Notes\n\n{example}\n\n## Other\n\n- other\n", encoding="utf-8"
        )
        _session(project_dir, underscore)
        adapter = ClaudeCodeAdapter(memory_dir, project_path=underscore)
        release = {"category": "project", "headroom_id": "mem_0001", "source_agent": "headroom"}
        assert (
            await adapter.write_memories([{"content": "Release\nmy_app ships with tox", **release}])
            == 1
        )
        text = (memory_dir / "MEMORY.md").read_text(encoding="utf-8")
        assert example in text
        after = text.split(example)[1]
        assert "## Other\n\n- other" in after
        assert after.count("## Headroom Shared Memory") == 1
