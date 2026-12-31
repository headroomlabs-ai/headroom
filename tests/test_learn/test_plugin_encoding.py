"""Regression tests for #1202 — the ``learn`` session scanners must read agent
transcripts as UTF-8 with replacement, so a stray non-UTF-8 byte cannot abort
(or silently drop) a scan.

``0x9d`` is undefined in cp1252 *and* an invalid UTF-8 start byte, so a bare
``open()`` fails on it regardless of the host locale. Before the fix this made
the Codex JSONL scanner raise ``UnicodeDecodeError`` (the scan caught only
``OSError``), aborting the whole cross-agent run, while the Claude scanner
caught it and silently dropped the session.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from headroom.learn.lookups import detect_repeated_lookups
from headroom.learn.loops import detect_loops
from headroom.learn.models import SessionData
from headroom.learn.plugins.claude import ClaudeCodePlugin
from headroom.learn.plugins.codex import CodexPlugin


def _stray_byte_line() -> bytes:
    # A line that is neither valid UTF-8 nor decodable in cp1252.
    return b"\x9d arrow \xe2\x86\x92 junk\n"


def test_claude_scan_recovers_session_with_stray_byte(tmp_path: Path) -> None:
    jsonl = tmp_path / "session.jsonl"
    valid = json.dumps(
        {"type": "assistant", "message": {"usage": {"input_tokens": 5}}, "text": "em — arrow →"}
    )
    jsonl.write_bytes(valid.encode() + b"\n" + _stray_byte_line())

    result = ClaudeCodePlugin(claude_dir=tmp_path)._scan_session(jsonl)

    # Before the fix this returned None (session silently dropped); now the
    # valid line is read and the stray-byte line is skipped, not fatal.
    assert result is not None
    assert result.session_id == "session"
    assert result.total_input_tokens == 5


def test_codex_jsonl_scan_does_not_crash_on_stray_byte(tmp_path: Path) -> None:
    jsonl = tmp_path / "rollout.jsonl"
    meta = json.dumps({"type": "session_meta", "payload": {"id": "abc"}})
    jsonl.write_bytes(meta.encode() + b"\n" + _stray_byte_line())

    # Before the fix this raised UnicodeDecodeError and aborted the run.
    result = CodexPlugin()._scan_jsonl_session(jsonl)

    assert result is None or isinstance(result, SessionData)


def test_codex_rollout_keeps_the_directory_it_ran_in(tmp_path: Path) -> None:
    # Codex pools every repository's rollouts into one project; learn needs each one's cwd.
    jsonl = tmp_path / "rollout.jsonl"
    lines = [
        {"type": "session_meta", "payload": {"id": "abc", "cwd": "/work/app"}},
        {
            "type": "response_item",
            "payload": {
                "type": "function_call",
                "call_id": "c1",
                "name": "shell",
                "arguments": json.dumps({"command": ["cat", "README.md"]}),
            },
        },
        {
            "type": "response_item",
            "payload": {"type": "function_call_output", "call_id": "c1", "output": "hello"},
        },
    ]
    jsonl.write_text("\n".join(json.dumps(line) for line in lines))

    result = CodexPlugin()._scan_jsonl_session(jsonl)

    assert result is not None
    assert result.cwd == "/work/app"

    # Without a cwd the rollout names no checkout: its relative paths are not the project's.
    del lines[0]["payload"]["cwd"]
    jsonl.write_text("\n".join(json.dumps(line) for line in lines))

    result = CodexPlugin()._scan_jsonl_session(jsonl)

    assert result is not None
    assert result.cwd is None


@pytest.mark.parametrize("cwd", ["", "."])
def test_codex_rollouts_with_an_empty_or_relative_cwd_name_no_checkout(
    tmp_path: Path, cwd: str
) -> None:
    # Neither "" nor "." says which checkout ran `cat README.md`: no session may count it.
    sessions = []
    for n in range(3):
        jsonl = tmp_path / f"rollout{n}.jsonl"
        lines = [
            {"type": "session_meta", "payload": {"id": f"s{n}", "cwd": cwd}},
            {
                "type": "response_item",
                "payload": {
                    "type": "function_call",
                    "call_id": f"c{n}",
                    "name": "exec_command",
                    "arguments": json.dumps({"cmd": "cat README.md"}),
                },
            },
            {
                "type": "response_item",
                "payload": {"type": "function_call_output", "call_id": f"c{n}", "output": "hi"},
            },
        ]
        jsonl.write_text("\n".join(json.dumps(line) for line in lines))
        session = CodexPlugin()._scan_jsonl_session(jsonl)
        assert session is not None
        assert session.cwd is None
        sessions.append(session)

    assert detect_repeated_lookups(sessions, (Path("/repo"),)) == []


def test_codex_shell_command_reads_count_as_repeated_lookups(tmp_path: Path) -> None:
    # Codex's shell_command tool (its Windows default) records {"command", "workdir"};
    # learn must treat it as a shell call, like `shell` and `exec_command`.
    sessions = []
    for n in range(3):
        jsonl = tmp_path / f"rollout{n}.jsonl"
        lines = [
            {"type": "session_meta", "payload": {"id": f"s{n}", "cwd": "/repo"}},
            {
                "type": "response_item",
                "payload": {
                    "type": "function_call",
                    "call_id": f"c{n}",
                    "name": "shell_command",
                    "arguments": json.dumps(
                        {"command": "cat README.md", "workdir": "/repo", "timeout_ms": 10000}
                    ),
                },
            },
            {
                "type": "response_item",
                "payload": {"type": "function_call_output", "call_id": f"c{n}", "output": "hi"},
            },
        ]
        jsonl.write_text("\n".join(json.dumps(line) for line in lines))
        session = CodexPlugin()._scan_jsonl_session(jsonl)
        assert session is not None
        [call] = session.tool_calls
        assert (call.name, call.input_summary) == ("Bash", "cat README.md")
        sessions.append(session)

    [lookup] = detect_repeated_lookups(sessions, (Path("/repo"),))
    assert (lookup.kind, lookup.target, lookup.sessions) == ("read", "README.md", 3)


@pytest.mark.parametrize("template", ["cat reports/{n}.txt", "cat {n}"])
def test_codex_shell_command_reads_of_numbered_files_are_not_a_loop(
    tmp_path: Path, template: str
) -> None:
    # One rollout reading three files named by a number: three reads, not a re-fetch.
    lines = [{"type": "session_meta", "payload": {"id": "s", "cwd": "/repo"}}]
    for n in range(3):
        arguments = {"command": template.format(n=n), "workdir": "/repo", "timeout_ms": 10000}
        lines += [
            {
                "type": "response_item",
                "payload": {
                    "type": "function_call",
                    "call_id": f"c{n}",
                    "name": "shell_command",
                    "arguments": json.dumps(arguments),
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "function_call_output",
                    "call_id": f"c{n}",
                    "output": "x" * 4000,
                },
            },
        ]
    jsonl = tmp_path / "rollout.jsonl"
    jsonl.write_text("\n".join(json.dumps(line) for line in lines))
    session = CodexPlugin()._scan_jsonl_session(jsonl)
    assert session is not None
    assert len(session.tool_calls) == 3

    assert detect_loops([session]) == []
