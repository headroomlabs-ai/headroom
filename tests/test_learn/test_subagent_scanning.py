"""The Claude scanner must descend into subagent and workflow transcripts.

Claude Code writes a main session at ``<project>/<uuid>.jsonl`` and nests the
transcripts it spawns under ``<project>/<uuid>/subagents/**`` (subagents) and
``.../subagents/workflows/**`` (workflow agents). Each nested transcript is a
separate context window with its own token spend and its own tool-call
failures, so ``headroom learn`` must see them — not just the top-level session.
"""

from __future__ import annotations

import json
from pathlib import Path

from headroom.learn.models import ProjectInfo
from headroom.learn.plugins.claude import ClaudeCodePlugin


def _write_session(path: Path, out: str | list = "x" * 400) -> None:
    """Write a minimal Claude Code session: one tool_use paired with a result."""
    lines = [
        {
            "type": "assistant",
            "message": {
                "usage": {"input_tokens": 100, "output_tokens": 10},
                "content": [
                    {
                        "type": "tool_use",
                        "id": "u1",
                        "name": "Read",
                        "input": {"file_path": "/a.py"},
                    }
                ],
            },
        },
        {
            "type": "user",
            "message": {"content": [{"type": "tool_result", "tool_use_id": "u1", "content": out}]},
        },
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(line) for line in lines))


def test_scan_survives_null_message_line(tmp_path: Path) -> None:
    # A single line with an explicit {"message": null} must not crash the scan
    # (the per-file guard only catches OSError/UnicodeDecodeError, so an
    # AttributeError here would abort the whole `learn` run). The valid tool_use
    # pair around it must still be parsed.
    path = tmp_path / "main-uuid.jsonl"
    lines = [
        {"type": "assistant", "message": None},
        {
            "type": "assistant",
            "message": {
                "usage": {"input_tokens": 100, "output_tokens": 10},
                "content": [
                    {
                        "type": "tool_use",
                        "id": "u1",
                        "name": "Read",
                        "input": {"file_path": "/a.py"},
                    }
                ],
            },
        },
        {"type": "user", "message": None},
        {
            "type": "user",
            "message": {
                "content": [{"type": "tool_result", "tool_use_id": "u1", "content": "x" * 400}]
            },
        },
    ]
    path.write_text("\n".join(json.dumps(line) for line in lines))

    plugin = ClaudeCodePlugin()
    session = plugin._scan_session(path)

    assert session is not None
    assert len(session.tool_calls) == 1
    assert session.total_input_tokens == 100


def test_list_tool_result_content_is_read_as_its_text(tmp_path: Path) -> None:
    # MCP, Agent and image Read results are stored as a list of blocks. The
    # output is their text, not the list's repr with an image's base64 in it.
    path = tmp_path / "main-uuid.jsonl"
    image = {"type": "image", "source": {"type": "base64", "data": "A" * 4000}}
    _write_session(path, out=[{"type": "text", "text": "Error: not found"}, image])

    session = ClaudeCodePlugin()._scan_session(path)

    assert session is not None
    (call,) = session.tool_calls
    assert call.output == "Error: not found"
    assert call.output_bytes == len("Error: not found")


def test_scan_project_discovers_subagent_and_workflow_transcripts(tmp_path: Path) -> None:
    _write_session(tmp_path / "main-uuid.jsonl")
    _write_session(tmp_path / "main-uuid" / "subagents" / "agent-1.jsonl")
    _write_session(tmp_path / "main-uuid" / "subagents" / "workflows" / "wf_1" / "agent-2.jsonl")

    plugin = ClaudeCodePlugin()
    project = ProjectInfo(name="p", project_path=tmp_path, data_path=tmp_path)
    sessions = plugin.scan_project(project, max_workers=1)

    assert len(sessions) == 3
    assert sorted(s.source for s in sessions) == ["main", "subagent", "workflow"]
    # Nested transcripts name the session that spawned them.
    assert sorted(s.parent_session_id for s in sessions) == ["", "main-uuid", "main-uuid"]


def test_main_only_restricts_to_top_level(tmp_path: Path) -> None:
    _write_session(tmp_path / "main-uuid.jsonl")
    _write_session(tmp_path / "main-uuid" / "subagents" / "agent-1.jsonl")

    plugin = ClaudeCodePlugin()
    project = ProjectInfo(name="p", project_path=tmp_path, data_path=tmp_path)
    sessions = plugin.scan_project(project, max_workers=1, include_subagents=False)

    assert len(sessions) == 1
    assert sessions[0].source == "main"


def test_subagents_found_in_parallel_scan(tmp_path: Path) -> None:
    # Multiple files force the ThreadPool path; nested transcripts must still appear.
    _write_session(tmp_path / "main-a.jsonl")
    _write_session(tmp_path / "main-b.jsonl")
    _write_session(tmp_path / "main-a" / "subagents" / "agent-1.jsonl")

    plugin = ClaudeCodePlugin()
    project = ProjectInfo(name="p", project_path=tmp_path, data_path=tmp_path)
    sessions = plugin.scan_project(project, max_workers=4)

    assert len(sessions) == 3
    assert sum(1 for s in sessions if s.source == "subagent") == 1


def test_prompt_stored_as_text_blocks_is_a_user_message(tmp_path: Path) -> None:
    # stream-json input and prompts with a pasted image are stored as blocks.
    def text(value: str) -> dict:
        return {"type": "text", "text": value}

    def line(*blocks: dict, **extra: object) -> dict:
        return {"type": "user", "message": {"role": "user", "content": list(blocks)}, **extra}

    result = {"type": "tool_result", "tool_use_id": "u1", "content": "ok"}
    path = tmp_path / "main-uuid.jsonl"
    lines = [
        line({"type": "image", "source": {}}, text("Use uv, "), text("not pip")),
        line(text("Base directory for this skill: /skills/x"), isMeta=True),
        line(result, text("note next to a result")),
        line(text("[Request interrupted by user]")),
        line(text(" ")),
        # Not text at all: skipped, and the prompts around it still count.
        line({"type": "text", "text": {"message": "opaque"}}, {"type": "text", "text": 7}),
        line(text("x" * 600)),
    ]
    path.write_text("\n".join(json.dumps(entry) for entry in lines))

    session = ClaudeCodePlugin()._scan_session(path)

    assert session is not None
    assert [(e.type, e.text) for e in session.events] == [
        ("user_message", "Use uv, \nnot pip"),
        ("interruption", "[Request interrupted by user]"),
        ("user_message", "x" * 500),
    ]
