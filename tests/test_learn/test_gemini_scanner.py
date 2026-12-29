"""Unit tests for GeminiScanner — Google Gemini CLI session parsing.

Tests use synthetic session data in tmp directories, no real Gemini data needed.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest

from headroom.learn.loops import detect_loops
from headroom.learn.models import ProjectInfo, Recommendation, RecommendationTarget
from headroom.learn.scanner import GeminiScanner
from headroom.learn.writer import GeminiWriter

# =============================================================================
# Helpers
# =============================================================================


def _make_gemini_session(
    messages: list[dict],
    session_id: str = "session-2026-04-09T10-00-abc123",
) -> dict:
    """Wrap messages in a Gemini session JSON structure."""
    return {
        "id": session_id,
        "messages": messages,
    }


def _write_json_session(chats_dir: Path, data: dict, name: str = "session-test.json") -> Path:
    """Write a session JSON file to a chats directory."""
    path = chats_dir / name
    path.write_text(json.dumps(data))
    return path


def _write_jsonl_session(
    chats_dir: Path, records: list[dict], name: str = "session-test.jsonl"
) -> Path:
    """Write a session JSONL file to a chats directory."""
    path = chats_dir / name
    path.write_text("\n".join(json.dumps(r) for r in records))
    return path


def _setup_gemini_dir(tmp_path: Path) -> tuple[Path, Path]:
    """Create ~/.gemini/tmp/<project>/chats/ directory structure."""
    gemini_dir = tmp_path / ".gemini"
    project_dir = gemini_dir / "tmp" / "abc123"
    chats_dir = project_dir / "chats"
    chats_dir.mkdir(parents=True)
    return gemini_dir, chats_dir


# =============================================================================
# Project Discovery
# =============================================================================


class TestProjectDiscovery:
    def test_no_gemini_dir(self, tmp_path):
        scanner = GeminiScanner(gemini_dir=tmp_path / ".gemini")
        assert scanner.discover_projects() == []

    def test_empty_tmp_dir(self, tmp_path):
        (tmp_path / ".gemini" / "tmp").mkdir(parents=True)
        scanner = GeminiScanner(gemini_dir=tmp_path / ".gemini")
        assert scanner.discover_projects() == []

    def test_no_session_files(self, tmp_path):
        chats_dir = tmp_path / ".gemini" / "tmp" / "proj1" / "chats"
        chats_dir.mkdir(parents=True)
        scanner = GeminiScanner(gemini_dir=tmp_path / ".gemini")
        assert scanner.discover_projects() == []

    def test_discovers_project_with_sessions(self, tmp_path):
        gemini_dir, chats_dir = _setup_gemini_dir(tmp_path)
        session = _make_gemini_session(
            [
                {"role": "user", "parts": [{"text": "hello"}]},
                {
                    "role": "model",
                    "parts": [
                        {"functionCall": {"name": "read_file", "args": {"path": "/tmp/test.py"}}},
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": "read_file",
                                "response": {"output": "print('hello')"},
                            }
                        },
                    ],
                },
            ]
        )
        _write_json_session(chats_dir, session)

        scanner = GeminiScanner(gemini_dir=gemini_dir)
        projects = scanner.discover_projects()
        assert len(projects) == 1
        assert projects[0].data_path == chats_dir

    def test_detects_project_path_from_jsonl_cwd(self, tmp_path):
        # A JSONL session must not be read with a whole-file json.load (which
        # raises on the 2nd line and silently fell back to cwd). The project
        # cwd carried in the session_metadata line must be recovered.
        gemini_dir, chats_dir = _setup_gemini_dir(tmp_path)
        project = tmp_path / "myproject"
        project.mkdir()
        session_path = _write_jsonl_session(
            chats_dir,
            [
                {"type": "session_metadata", "id": "s1", "cwd": str(project)},
                {"type": "user", "parts": [{"text": "hi"}]},
            ],
        )

        scanner = GeminiScanner(gemini_dir=gemini_dir)
        assert scanner._detect_project_path(session_path) == project


# =============================================================================
# JSON Session Parsing
# =============================================================================


class TestJsonSessionParsing:
    @pytest.mark.parametrize(
        "call_ids,response_ids,response_order",
        [
            (("a", "b"), ("a", "b"), ("a", "b")),
            (("a", "b"), ("b", "a"), ("b", "a")),
            ((None, None), (None, None), ("a", "b")),
            (("a", "b"), (None, None), ("a", "b")),
            ((None, None), ("a", "b"), ("a", "b")),
        ],
    )
    def test_parallel_same_name_calls(self, tmp_path, call_ids, response_ids, response_order):
        scanner = GeminiScanner(gemini_dir=tmp_path)
        messages = [
            {
                "role": "model",
                "parts": [
                    {
                        "functionCall": {
                            "name": "read_file",
                            "args": {"path": path},
                            **({"id": call_id} if call_id is not None else {}),
                        }
                    }
                    for path, call_id in zip(("a", "b"), call_ids)
                ],
            },
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "name": "read_file",
                            "response": {"output": output},
                            **({"id": response_id} if response_id is not None else {}),
                        }
                    }
                    for output, response_id in zip(response_order, response_ids)
                ],
            },
        ]

        session = scanner._parse_messages("s1", messages)

        assert [(tc.input_data, tc.output) for tc in session.tool_calls] == [
            ({"path": path}, path) for path in response_order
        ]

    def test_parallel_same_name_calls_count_as_a_loop(self, tmp_path):
        scanner = GeminiScanner(gemini_dir=tmp_path)
        call = {"functionCall": {"name": "read_file", "args": {"path": "a"}}}
        response = {"functionResponse": {"name": "read_file", "response": {"output": "a"}}}
        messages = [
            {"role": "model", "parts": [call, call, call]},
            {"role": "user", "parts": [response, response, response]},
        ]

        session = scanner._parse_messages("s1", messages)

        assert len({tc.tool_call_id for tc in session.tool_calls}) == 3
        loops = detect_loops([session])
        assert [loop.count for loop in loops] == [3]

    def test_unanswered_call_does_not_take_later_result(self, tmp_path):
        scanner = GeminiScanner(gemini_dir=tmp_path)
        messages = [
            {
                "role": "model",
                "parts": [{"functionCall": {"name": "read_file", "args": {"path": "a"}}}],
            },
            {
                "role": "model",
                "parts": [{"functionCall": {"name": "read_file", "args": {"path": "b"}}}],
            },
            {
                "role": "user",
                "parts": [{"functionResponse": {"name": "read_file", "response": {"output": "b"}}}],
            },
        ]

        session = scanner._parse_messages("s1", messages)

        assert [(tc.input_data, tc.output) for tc in session.tool_calls] == [({"path": "b"}, "b")]

    def test_mixed_id_responses_keep_exact_match(self, tmp_path):
        scanner = GeminiScanner(gemini_dir=tmp_path)
        messages = [
            {
                "role": "model",
                "parts": [
                    {"functionCall": {"name": "read_file", "id": "a", "args": {"path": "a.py"}}},
                    {"functionCall": {"name": "read_file", "args": {"path": "b.py"}}},
                ],
            },
            {
                "role": "user",
                "parts": [
                    {"functionResponse": {"name": "read_file", "response": {"output": "b"}}},
                    {
                        "functionResponse": {
                            "name": "read_file",
                            "id": "a",
                            "response": {"output": "a"},
                        }
                    },
                ],
            },
        ]

        session = scanner._parse_messages("s1", messages)

        assert [(tc.input_data, tc.output) for tc in session.tool_calls] == [
            ({"path": "b.py"}, "b"),
            ({"path": "a.py"}, "a"),
        ]

    def test_malformed_ids_treated_as_missing(self, tmp_path):
        gemini_dir, chats_dir = _setup_gemini_dir(tmp_path)
        session = _make_gemini_session(
            [
                {
                    "role": "model",
                    "parts": [
                        {"functionCall": {"name": "read_file", "args": {"path": "a.py"}}},
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": "read_file",
                                "id": [],
                                "response": {"output": "a"},
                            }
                        },
                    ],
                },
                {
                    "role": "model",
                    "parts": [
                        {"functionCall": {"name": "read_file", "id": {}, "args": {"path": "b.py"}}},
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {"functionResponse": {"name": "read_file", "response": {"output": "b"}}},
                    ],
                },
            ]
        )
        _write_json_session(chats_dir, session)

        scanner = GeminiScanner(gemini_dir=gemini_dir)
        sessions = scanner.scan_project(scanner.discover_projects()[0])

        assert len(sessions) == 1
        assert [(tc.input_data, tc.output) for tc in sessions[0].tool_calls] == [
            ({"path": "a.py"}, "a"),
            ({"path": "b.py"}, "b"),
        ]

    def test_basic_tool_call(self, tmp_path):
        gemini_dir, chats_dir = _setup_gemini_dir(tmp_path)
        session = _make_gemini_session(
            [
                {"role": "user", "parts": [{"text": "read the config file"}]},
                {
                    "role": "model",
                    "parts": [
                        {
                            "functionCall": {
                                "name": "read_file",
                                "args": {"path": "/app/config.yaml"},
                            }
                        },
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": "read_file",
                                "response": {"output": "port: 8080\nhost: localhost"},
                            }
                        },
                    ],
                },
                {"role": "model", "parts": [{"text": "The config has port 8080."}]},
            ]
        )
        _write_json_session(chats_dir, session)

        scanner = GeminiScanner(gemini_dir=gemini_dir)
        projects = scanner.discover_projects()
        sessions = scanner.scan_project(projects[0])

        assert len(sessions) == 1
        assert len(sessions[0].tool_calls) == 1
        tc = sessions[0].tool_calls[0]
        assert tc.name == "Read"  # Normalized from read_file
        assert tc.output == "port: 8080\nhost: localhost"
        assert not tc.is_error

    def test_token_counts_not_double_counted(self, tmp_path):
        # promptTokenCount is the full input (cachedContentTokenCount is a subset
        # of it) and totalTokenCount == prompt + candidates, so the input must be
        # promptTokenCount and the output candidatesTokenCount, each once.
        gemini_dir, _ = _setup_gemini_dir(tmp_path)
        scanner = GeminiScanner(gemini_dir=gemini_dir)
        messages = [
            {
                "role": "model",
                "parts": [{"text": "ok"}],
                "usageMetadata": {
                    "promptTokenCount": 1000,
                    "cachedContentTokenCount": 300,
                    "candidatesTokenCount": 500,
                    "totalTokenCount": 1500,
                },
            },
        ]

        session = scanner._parse_messages("s1", messages)

        assert session.total_input_tokens == 1000
        assert session.total_output_tokens == 500

    def test_multiple_tool_calls(self, tmp_path):
        gemini_dir, chats_dir = _setup_gemini_dir(tmp_path)
        session = _make_gemini_session(
            [
                {"role": "user", "parts": [{"text": "find and read test files"}]},
                {
                    "role": "model",
                    "parts": [
                        {
                            "functionCall": {
                                "name": "search_files",
                                "args": {"pattern": "test_*.py"},
                            }
                        },
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": "search_files",
                                "response": {"output": "tests/test_main.py\ntests/test_utils.py"},
                            }
                        },
                    ],
                },
                {
                    "role": "model",
                    "parts": [
                        {
                            "functionCall": {
                                "name": "read_file",
                                "args": {"path": "tests/test_main.py"},
                            }
                        },
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": "read_file",
                                "response": {"output": "def test_main(): pass"},
                            }
                        },
                    ],
                },
            ]
        )
        _write_json_session(chats_dir, session)

        scanner = GeminiScanner(gemini_dir=gemini_dir)
        projects = scanner.discover_projects()
        sessions = scanner.scan_project(projects[0])

        assert len(sessions[0].tool_calls) == 2
        assert sessions[0].tool_calls[0].name == "Glob"  # search_files → Glob
        assert sessions[0].tool_calls[1].name == "Read"  # read_file → Read

    def test_error_detection(self, tmp_path):
        gemini_dir, chats_dir = _setup_gemini_dir(tmp_path)
        session = _make_gemini_session(
            [
                {
                    "role": "model",
                    "parts": [
                        {"functionCall": {"name": "read_file", "args": {"path": "/missing.txt"}}},
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": "read_file",
                                "response": {
                                    "output": "FileNotFoundError: No such file or directory: '/missing.txt'"
                                },
                            }
                        },
                    ],
                },
            ]
        )
        _write_json_session(chats_dir, session)

        scanner = GeminiScanner(gemini_dir=gemini_dir)
        projects = scanner.discover_projects()
        sessions = scanner.scan_project(projects[0])

        tc = sessions[0].tool_calls[0]
        assert tc.is_error
        assert tc.error_category.value == "file_not_found"

    def test_shell_command_normalized(self, tmp_path):
        gemini_dir, chats_dir = _setup_gemini_dir(tmp_path)
        session = _make_gemini_session(
            [
                {
                    "role": "model",
                    "parts": [
                        {
                            "functionCall": {
                                "name": "run_shell_command",
                                "args": {"command": "ls -la"},
                            }
                        },
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": "run_shell_command",
                                "response": {
                                    "output": "total 0\ndrwxr-xr-x 2 user user 64 Apr 9 10:00 ."
                                },
                            }
                        },
                    ],
                },
            ]
        )
        _write_json_session(chats_dir, session)

        scanner = GeminiScanner(gemini_dir=gemini_dir)
        projects = scanner.discover_projects()
        sessions = scanner.scan_project(projects[0])

        assert sessions[0].tool_calls[0].name == "Bash"

    def test_user_messages_extracted(self, tmp_path):
        gemini_dir, chats_dir = _setup_gemini_dir(tmp_path)
        session = _make_gemini_session(
            [
                {"role": "user", "parts": [{"text": "What files are in this project?"}]},
                {
                    "role": "model",
                    "parts": [
                        {"functionCall": {"name": "search_files", "args": {"pattern": "*"}}},
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": "search_files",
                                "response": {"output": "main.py"},
                            }
                        },
                    ],
                },
                {"role": "user", "parts": [{"text": "Now run the tests"}]},
            ]
        )
        _write_json_session(chats_dir, session)

        scanner = GeminiScanner(gemini_dir=gemini_dir)
        projects = scanner.discover_projects()
        sessions = scanner.scan_project(projects[0])

        user_events = [e for e in sessions[0].events if e.type == "user_message"]
        assert len(user_events) == 2
        assert "What files" in user_events[0].text
        assert "run the tests" in user_events[1].text

    def test_array_format_messages(self, tmp_path):
        """Sessions stored as bare array of messages (no wrapper object)."""
        gemini_dir, chats_dir = _setup_gemini_dir(tmp_path)
        messages = [
            {
                "role": "model",
                "parts": [
                    {
                        "functionCall": {
                            "name": "write_file",
                            "args": {"path": "test.py", "content": "pass"},
                        }
                    },
                ],
            },
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "name": "write_file",
                            "response": {"output": "File written"},
                        }
                    },
                ],
            },
        ]
        _write_json_session(chats_dir, messages)  # Write array directly

        scanner = GeminiScanner(gemini_dir=gemini_dir)
        projects = scanner.discover_projects()
        sessions = scanner.scan_project(projects[0])

        assert len(sessions) == 1
        assert sessions[0].tool_calls[0].name == "Write"

    def test_no_tool_calls_returns_empty(self, tmp_path):
        """Session with only text (no tool calls) produces no tool_calls."""
        gemini_dir, chats_dir = _setup_gemini_dir(tmp_path)
        session = _make_gemini_session(
            [
                {"role": "user", "parts": [{"text": "What is Python?"}]},
                {"role": "model", "parts": [{"text": "Python is a programming language."}]},
            ]
        )
        _write_json_session(chats_dir, session)

        scanner = GeminiScanner(gemini_dir=gemini_dir)
        projects = scanner.discover_projects()
        sessions = scanner.scan_project(projects[0])

        # No tool calls → session filtered out
        assert len(sessions) == 0


# =============================================================================
# JSONL Session Parsing
# =============================================================================


class TestJsonlSessionParsing:
    def test_basic_jsonl_session(self, tmp_path):
        gemini_dir, chats_dir = _setup_gemini_dir(tmp_path)
        records = [
            {"type": "session_metadata", "id": "ses-001"},
            {"role": "user", "parts": [{"text": "list files"}]},
            {
                "role": "model",
                "parts": [
                    {"functionCall": {"name": "run_shell_command", "args": {"command": "ls"}}},
                ],
            },
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "name": "run_shell_command",
                            "response": {"output": "main.py\ntest.py"},
                        }
                    },
                ],
            },
        ]
        _write_jsonl_session(chats_dir, records)

        scanner = GeminiScanner(gemini_dir=gemini_dir)
        projects = scanner.discover_projects()
        sessions = scanner.scan_project(projects[0])

        assert len(sessions) == 1
        assert sessions[0].tool_calls[0].name == "Bash"
        assert "main.py" in sessions[0].tool_calls[0].output

    def test_jsonl_type_field_roles(self, tmp_path):
        """JSONL records where role is in the 'type' field (user/gemini)."""
        gemini_dir, chats_dir = _setup_gemini_dir(tmp_path)
        records = [
            {
                "type": "gemini",
                "parts": [
                    {"functionCall": {"name": "read_file", "args": {"path": "README.md"}}},
                ],
            },
            {
                "type": "user",
                "parts": [
                    {"functionResponse": {"name": "read_file", "response": {"output": "# Hello"}}},
                ],
            },
        ]
        _write_jsonl_session(chats_dir, records)

        scanner = GeminiScanner(gemini_dir=gemini_dir)
        projects = scanner.discover_projects()
        sessions = scanner.scan_project(projects[0])

        assert len(sessions) == 1
        assert sessions[0].tool_calls[0].name == "Read"


# =============================================================================
# Tool Name Normalization
# =============================================================================


class TestToolNameNormalization:
    def test_all_known_names(self):
        from headroom.learn._shared import normalize_tool_name

        assert normalize_tool_name("run_shell_command") == "Bash"
        assert normalize_tool_name("shell") == "Bash"
        assert normalize_tool_name("execute_command") == "Bash"
        assert normalize_tool_name("read_file") == "Read"
        assert normalize_tool_name("read_many_files") == "Read"
        assert normalize_tool_name("write_file") == "Write"
        assert normalize_tool_name("write_new_file") == "Write"
        assert normalize_tool_name("create_file") == "Write"
        assert normalize_tool_name("edit_file") == "Edit"
        assert normalize_tool_name("replace_in_file") == "Edit"
        assert normalize_tool_name("search_files") == "Glob"
        assert normalize_tool_name("find_files") == "Glob"
        assert normalize_tool_name("grep") == "Grep"
        assert normalize_tool_name("search_text") == "Grep"
        assert normalize_tool_name("list_directory") == "Glob"

    def test_unknown_name_preserved(self):
        from headroom.learn._shared import normalize_tool_name

        assert normalize_tool_name("custom_tool") == "custom_tool"


# =============================================================================
# Writer Integration
# =============================================================================


class TestGeminiWriter:
    def test_writes_to_gemini_md(self, tmp_path):
        proj = ProjectInfo(name="gemini-test", project_path=tmp_path, data_path=tmp_path)
        recs = [
            Recommendation(
                target=RecommendationTarget.CONTEXT_FILE,
                section="Commands",
                content="- Use `python -m pytest`",
                confidence=0.9,
                evidence_count=5,
            ),
        ]

        writer = GeminiWriter()
        result = writer.write(recs, proj, dry_run=False)

        assert len(result.files_written) == 1
        assert result.files_written[0].name == "GEMINI.md"
        content = (tmp_path / "GEMINI.md").read_text()
        assert "python -m pytest" in content

    def test_empty_recs_no_write(self, tmp_path):
        proj = ProjectInfo(name="clean", project_path=tmp_path, data_path=tmp_path)
        writer = GeminiWriter()
        result = writer.write([], proj, dry_run=False)
        assert result.files_written == []
        assert not (tmp_path / "GEMINI.md").exists()

    def test_dry_run(self, tmp_path):
        proj = ProjectInfo(name="test", project_path=tmp_path, data_path=tmp_path)
        recs = [
            Recommendation(
                target=RecommendationTarget.CONTEXT_FILE,
                section="Test",
                content="- test",
                confidence=0.8,
                evidence_count=3,
            ),
        ]

        writer = GeminiWriter()
        result = writer.write(recs, proj, dry_run=True)

        assert result.dry_run is True
        assert len(result.files_written) == 1
        # Dry run should NOT create the file
        assert not (tmp_path / "GEMINI.md").exists()

    @pytest.mark.windows_newline
    def test_writer_respects_custom_target(self, tmp_path, monkeypatch):
        proj = ProjectInfo(name="test", project_path=tmp_path, data_path=tmp_path)
        recs = [
            Recommendation(
                target=RecommendationTarget.CONTEXT_FILE,
                section="Commands",
                content="- Run with rtk",
            ),
        ]
        # Spy on the newline kwarg: on POSIX no artifact can reveal an unpinned
        # write, since only Windows translates "\n" (see TestNewlineContract).
        newlines: list[str | None] = []
        original = Path.write_text

        def spy(self, data, encoding=None, errors=None, newline=None):
            newlines.append(newline)
            return original(self, data, encoding=encoding, errors=errors, newline=newline)

        monkeypatch.setattr(Path, "write_text", spy)
        writer = GeminiWriter(context_target="AGENTS.md")
        result = writer.write(recs, proj, dry_run=False)

        assert newlines == ["\n"]
        assert len(result.files_written) == 1
        assert result.files_written[0].name == "AGENTS.md"
        assert (tmp_path / "AGENTS.md").exists()
        assert "Run with rtk" in (tmp_path / "AGENTS.md").read_text()


# =============================================================================
# Google Antigravity Discovery & Parsing
# =============================================================================


def _setup_antigravity_dir(
    tmp_path: Path,
    app_type: str = "antigravity-cli",
    conv_id: str = "conv-abc-123",
) -> tuple[Path, Path]:
    """Create ~/.gemini/<app>/brain/<conv_id>/.system_generated/logs/ structure."""
    gemini_dir = tmp_path / ".gemini"
    logs_dir = gemini_dir / app_type / "brain" / conv_id / ".system_generated" / "logs"
    logs_dir.mkdir(parents=True)
    return gemini_dir, logs_dir


class TestAntigravityDiscoveryAndParsing:
    def test_detects_antigravity_cli(self, tmp_path):
        gemini_dir, logs_dir = _setup_antigravity_dir(tmp_path, "antigravity-cli")
        (logs_dir / "transcript.jsonl").write_text('{"step_index":0}\n')
        scanner = GeminiScanner(gemini_dir=gemini_dir)
        assert scanner.detect() is True

    def test_detects_antigravity_ide(self, tmp_path):
        gemini_dir, logs_dir = _setup_antigravity_dir(tmp_path, "antigravity-ide")
        (logs_dir / "transcript.jsonl").write_text('{"step_index":0}\n')
        scanner = GeminiScanner(gemini_dir=gemini_dir)
        assert scanner.detect() is True

    def test_discovers_antigravity_project_from_cwd(self, tmp_path):
        project_dir = tmp_path / "my-project"
        project_dir.mkdir()
        (project_dir / "AGENTS.md").write_text("# Existing Agents\n")

        gemini_dir, logs_dir = _setup_antigravity_dir(tmp_path, "antigravity-cli")
        lines = [
            json.dumps(
                {
                    "step_index": 0,
                    "source": "USER_EXPLICIT",
                    "type": "USER_INPUT",
                    "content": "<USER_REQUEST>\nFix bug\n</USER_REQUEST>",
                }
            ),
            json.dumps(
                {
                    "step_index": 1,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "tool_calls": [
                        {
                            "name": "run_command",
                            "args": {"CommandLine": "npm test", "Cwd": str(project_dir)},
                        }
                    ],
                }
            ),
        ]
        (logs_dir / "transcript.jsonl").write_text("\n".join(lines))

        scanner = GeminiScanner(gemini_dir=gemini_dir)
        projects = scanner.discover_projects()

        assert len(projects) == 1
        assert projects[0].project_path == project_dir
        assert projects[0].name == "my-project"
        assert projects[0].context_file == project_dir / "AGENTS.md"

    def test_scans_antigravity_transcript_tool_calls_and_errors(self, tmp_path):
        project_dir = tmp_path / "my-project"
        project_dir.mkdir()

        gemini_dir, logs_dir = _setup_antigravity_dir(tmp_path, "antigravity-cli")
        lines = [
            json.dumps(
                {
                    "step_index": 0,
                    "source": "USER_EXPLICIT",
                    "type": "USER_INPUT",
                    "content": "<USER_REQUEST>\nRun lint\n</USER_REQUEST>",
                }
            ),
            json.dumps(
                {
                    "step_index": 1,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "content": "Running lint now",
                    "tool_calls": [
                        {
                            "name": "run_command",
                            "args": {"CommandLine": "npm run lint", "Cwd": str(project_dir)},
                        }
                    ],
                }
            ),
            json.dumps(
                {
                    "step_index": 2,
                    "source": "MODEL",
                    "type": "GENERIC",
                    "status": "ERROR",
                    "content": "ESLint output (JSON parse failed: EOF while parsing a value)",
                }
            ),
        ]
        (logs_dir / "transcript.jsonl").write_text("\n".join(lines))

        scanner = GeminiScanner(gemini_dir=gemini_dir)
        projects = scanner.discover_projects()
        assert len(projects) == 1

        sessions = scanner.scan_project(projects[0])
        assert len(sessions) == 1
        assert len(sessions[0].tool_calls) == 1
        tc = sessions[0].tool_calls[0]
        assert tc.name == "Bash"
        assert tc.is_error is True
        assert "npm run lint" in str(tc.input_data)
        user_events = [e for e in sessions[0].events if e.type == "user_message"]
        assert len(user_events) == 1
        assert user_events[0].text == "Run lint"

    def test_scan_skips_malformed_transcript_lines(self, tmp_path):
        project_dir = tmp_path / "my-project"
        project_dir.mkdir()

        gemini_dir, logs_dir = _setup_antigravity_dir(tmp_path, "antigravity-cli")
        lines = [
            json.dumps(
                {
                    "step_index": 0,
                    "source": "USER_EXPLICIT",
                    "type": "USER_INPUT",
                    "content": "<USER_REQUEST>\nRun lint\n</USER_REQUEST>",
                }
            ),
            '{"step_index": 1, "source": "MODEL", "type": "PLAN',
            json.dumps(
                {
                    "step_index": 2,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "tool_calls": [
                        {
                            "name": "run_command",
                            "args": {"CommandLine": "npm run lint", "Cwd": str(project_dir)},
                        }
                    ],
                }
            ),
            # Partially written final line of a live append-only transcript
            '{"step_index": 3, "source": "MODEL", "type": "GEN',
        ]
        (logs_dir / "transcript.jsonl").write_text("\n".join(lines))

        scanner = GeminiScanner(gemini_dir=gemini_dir)
        projects = scanner.discover_projects()
        assert len(projects) == 1

        sessions = scanner.scan_project(projects[0])
        assert len(sessions) == 1
        assert len(sessions[0].tool_calls) == 1
        assert "npm run lint" in str(sessions[0].tool_calls[0].input_data)
        user_events = [e for e in sessions[0].events if e.type == "user_message"]
        assert [e.text for e in user_events] == ["Run lint"]

    def test_discovers_antigravity_project_from_workspace_mapping(self, tmp_path):
        project_dir = tmp_path / "workspace-proj"
        project_dir.mkdir()

        gemini_dir, logs_dir = _setup_antigravity_dir(tmp_path, "antigravity-ide")
        lines = [
            json.dumps(
                {
                    "step_index": 0,
                    "source": "USER_EXPLICIT",
                    "type": "USER_INPUT",
                    "content": f"Active workspaces:\n{project_dir} -> MyCorpus\n",
                }
            ),
        ]
        (logs_dir / "transcript.jsonl").write_text("\n".join(lines))

        scanner = GeminiScanner(gemini_dir=gemini_dir)
        projects = scanner.discover_projects()

        assert len(projects) == 1
        assert projects[0].project_path == project_dir
        assert projects[0].name == "workspace-proj"

    def test_single_project_shared_across_gemini_cli_and_antigravity_cli_and_ide(self, tmp_path):
        project_dir = tmp_path / "shared-proj"
        project_dir.mkdir()
        (project_dir / "AGENTS.md").write_text("# Shared Project Agents\n")

        gemini_dir = tmp_path / ".gemini"

        # 1. Legacy Gemini CLI session
        chats_dir = gemini_dir / "tmp" / "hash-proj" / "chats"
        chats_dir.mkdir(parents=True)
        session_json = {
            "id": "gemini-cli-sess-1",
            "cwd": str(project_dir),
            "messages": [
                {"role": "user", "parts": [{"text": "run test"}]},
                {
                    "role": "model",
                    "parts": [
                        {
                            "functionCall": {
                                "name": "run_shell_command",
                                "args": {"command": "npm test"},
                            }
                        }
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": "run_shell_command",
                                "response": {"output": "pass"},
                            }
                        }
                    ],
                },
            ],
        }
        (chats_dir / "session-1.json").write_text(json.dumps(session_json))

        # 2. Two Antigravity CLI conversations
        for conv in ("conv-cli-1", "conv-cli-2"):
            logs_dir = (
                gemini_dir / "antigravity-cli" / "brain" / conv / ".system_generated" / "logs"
            )
            logs_dir.mkdir(parents=True)
            lines = [
                json.dumps(
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "content": f"CLI task in {conv}",
                    }
                ),
                json.dumps(
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "source": "MODEL",
                        "tool_calls": [
                            {
                                "name": "run_command",
                                "args": {"CommandLine": "npm test", "Cwd": str(project_dir)},
                            }
                        ],
                    }
                ),
                json.dumps(
                    {
                        "step_index": 2,
                        "type": "GENERIC",
                        "source": "MODEL",
                        "status": "DONE",
                        "content": "Tests passed",
                    }
                ),
            ]
            (logs_dir / "transcript.jsonl").write_text("\n".join(lines))

        # 3. Two Antigravity IDE conversations
        for conv in ("conv-ide-1", "conv-ide-2"):
            logs_dir = (
                gemini_dir / "antigravity-ide" / "brain" / conv / ".system_generated" / "logs"
            )
            logs_dir.mkdir(parents=True)
            lines = [
                json.dumps(
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "content": f"IDE task in {conv}",
                    }
                ),
                json.dumps(
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "source": "MODEL",
                        "tool_calls": [
                            {
                                "name": "run_command",
                                "args": {"CommandLine": "npm run build", "Cwd": str(project_dir)},
                            }
                        ],
                    }
                ),
                json.dumps(
                    {
                        "step_index": 2,
                        "type": "GENERIC",
                        "source": "MODEL",
                        "status": "DONE",
                        "content": "Build succeeded",
                    }
                ),
            ]
            (logs_dir / "transcript.jsonl").write_text("\n".join(lines))

        scanner = GeminiScanner(gemini_dir=gemini_dir)
        projects = scanner.discover_projects()

        # Exactly 1 project discovered, with aggregated source paths
        assert len(projects) == 1
        proj = projects[0]
        assert proj.project_path == project_dir
        data_paths = [proj.data_path, *proj.extra_data_paths]
        assert len(data_paths) == 5
        assert chats_dir in data_paths
        for app in ("antigravity-cli", "antigravity-ide"):
            for transcript in (gemini_dir / app / "brain").rglob("transcript.jsonl"):
                assert transcript in data_paths

        # Scan project aggregates all 5 sessions across all 3 locations, reusing
        # discovery's workspace mapping instead of re-reading every transcript.
        with mock.patch.object(
            GeminiScanner,
            "_detect_antigravity_project_path",
            side_effect=AssertionError("scan_project must not re-detect workspaces"),
        ):
            sessions = scanner.scan_project(proj)
        assert len(sessions) == 5

        # All session IDs must be unique
        session_ids = [s.session_id for s in sessions]
        assert len(set(session_ids)) == 5
        assert ".system_generated" not in session_ids

        # All tool call IDs must be unique
        all_tool_call_ids = [tc.tool_call_id for s in sessions for tc in s.tool_calls]
        assert len(all_tool_call_ids) == 5
        assert len(set(all_tool_call_ids)) == 5

    def test_distinct_session_and_tool_call_ids_across_conversations_and_sources(self, tmp_path):
        project_dir = tmp_path / "id-test-proj"
        project_dir.mkdir()
        gemini_dir = tmp_path / ".gemini"

        # Setup identical conversation subfolder names across different sources (CLI vs IDE)
        # to ensure the source prefix disambiguates them.
        for app in ("antigravity-cli", "antigravity-ide"):
            for conv in ("conv-shared", "conv-extra"):
                logs_dir = gemini_dir / app / "brain" / conv / ".system_generated" / "logs"
                logs_dir.mkdir(parents=True)
                lines = [
                    json.dumps(
                        {
                            "step_index": 0,
                            "type": "USER_INPUT",
                            "source": "USER_EXPLICIT",
                            "content": "task",
                        }
                    ),
                    json.dumps(
                        {
                            "step_index": 1,
                            "type": "PLANNER_RESPONSE",
                            "source": "MODEL",
                            "tool_calls": [
                                {
                                    "name": "run_command",
                                    "args": {"CommandLine": "ls", "Cwd": str(project_dir)},
                                },
                                {
                                    "name": "run_command",
                                    "args": {"CommandLine": "pwd", "Cwd": str(project_dir)},
                                },
                            ],
                        }
                    ),
                    json.dumps(
                        {
                            "step_index": 2,
                            "type": "GENERIC",
                            "source": "MODEL",
                            "status": "DONE",
                            "content": "ok",
                        }
                    ),
                    json.dumps(
                        {
                            "step_index": 3,
                            "type": "GENERIC",
                            "source": "MODEL",
                            "status": "DONE",
                            "content": "ok",
                        }
                    ),
                ]
                (logs_dir / "transcript.jsonl").write_text("\n".join(lines))

        scanner = GeminiScanner(gemini_dir=gemini_dir)
        projects = scanner.discover_projects()
        assert len(projects) == 1

        sessions = scanner.scan_project(projects[0])
        assert len(sessions) == 4

        # Distinct session IDs derived from conversation and source
        session_ids = [s.session_id for s in sessions]
        assert len(set(session_ids)) == 4
        assert ".system_generated" not in session_ids
        assert "antigravity-cli_conv-shared" in session_ids
        assert "antigravity-ide_conv-shared" in session_ids

        # Distinct tool call IDs
        call_ids = [tc.tool_call_id for s in sessions for tc in s.tool_calls]
        assert len(call_ids) == 8
        assert len(set(call_ids)) == 8

    def test_discovery_skips_non_object_records_without_error(self, tmp_path):
        project_dir = tmp_path / "resilient-proj"
        project_dir.mkdir()

        gemini_dir, logs_dir = _setup_antigravity_dir(
            tmp_path, "antigravity-cli", "conv-corrupt-start"
        )
        # Prepend null, string, number, array, boolean records before valid step
        lines = [
            "null",
            '"just a bare string"',
            "42",
            "[1, 2, 3]",
            "true",
            json.dumps(
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "content": "Hello",
                }
            ),
            json.dumps(
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "source": "MODEL",
                    "tool_calls": [
                        {
                            "name": "run_command",
                            "args": {"CommandLine": "make test", "Cwd": str(project_dir)},
                        }
                    ],
                }
            ),
            json.dumps(
                {
                    "step_index": 2,
                    "type": "GENERIC",
                    "source": "MODEL",
                    "status": "DONE",
                    "content": "Pass",
                }
            ),
        ]
        (logs_dir / "transcript.jsonl").write_text("\n".join(lines))

        scanner = GeminiScanner(gemini_dir=gemini_dir)
        # Must not raise AttributeError: 'NoneType' object has no attribute 'get'
        projects = scanner.discover_projects()
        assert len(projects) == 1
        assert projects[0].project_path == project_dir

        sessions = scanner.scan_project(projects[0])
        assert len(sessions) == 1
        assert len(sessions[0].tool_calls) == 1
        assert sessions[0].tool_calls[0].name == "Bash"


def _write_transcript(logs_dir: Path, steps: list[dict]) -> None:
    (logs_dir / "transcript.jsonl").write_text("\n".join(json.dumps(s) for s in steps))


def _run_command_step(index: int, command: str, cwd: Path) -> dict:
    return {
        "step_index": index,
        "source": "MODEL",
        "type": "PLANNER_RESPONSE",
        "tool_calls": [{"name": "run_command", "args": {"CommandLine": command, "Cwd": str(cwd)}}],
    }


class TestAntigravityToolResultPairing:
    def test_commentary_and_system_steps_do_not_consume_tool_results(self, tmp_path):
        project_dir = tmp_path / "app"
        project_dir.mkdir()
        gemini_dir, logs_dir = _setup_antigravity_dir(tmp_path)
        _write_transcript(
            logs_dir,
            [
                _run_command_step(0, "npm test", project_dir),
                {
                    "step_index": 1,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "content": "I will inspect the output",
                },
                {
                    "step_index": 2,
                    "source": "SYSTEM",
                    "type": "SYSTEM_MESSAGE",
                    "content": "Reminder from the system",
                },
                {
                    "step_index": 3,
                    "source": "SYSTEM_SDK",
                    "type": "EPHEMERAL_MESSAGE",
                    "content": "Auto-recall context",
                },
                {
                    "step_index": 4,
                    "source": "SYSTEM",
                    "type": "ERROR_MESSAGE",
                    "error": "API error (attempt 1): UNAVAILABLE",
                },
                {
                    "step_index": 5,
                    "source": "MODEL",
                    "type": "RUN_COMMAND",
                    "status": "ERROR",
                    "content": "The command failed with exit code: 1",
                },
            ],
        )

        scanner = GeminiScanner(gemini_dir=gemini_dir)
        [session] = scanner.scan_project(scanner.discover_projects()[0])

        [tc] = session.tool_calls
        assert tc.is_error is True
        assert tc.output == "The command failed with exit code: 1"

    def test_unanswered_call_does_not_shift_later_results(self, tmp_path):
        project_dir = tmp_path / "app"
        project_dir.mkdir()
        gemini_dir, logs_dir = _setup_antigravity_dir(tmp_path)
        _write_transcript(
            logs_dir,
            [
                _run_command_step(0, "npm run build", project_dir),
                # Interrupted: no result step for the build call
                _run_command_step(1, "npm test", project_dir),
                {
                    "step_index": 2,
                    "source": "MODEL",
                    "type": "RUN_COMMAND",
                    "status": "ERROR",
                    "content": "1 test failed",
                },
            ],
        )

        scanner = GeminiScanner(gemini_dir=gemini_dir)
        [session] = scanner.scan_project(scanner.discover_projects()[0])

        build, test = session.tool_calls
        assert (build.output, build.is_error) == ("", False)
        assert (test.output, test.is_error) == ("1 test failed", True)


class TestAntigravityProjectDetection:
    def test_prefers_command_cwd_over_search_and_listing_targets(self, tmp_path):
        app = tmp_path / "app"
        shared_lib = tmp_path / "shared-lib"
        app.mkdir()
        shared_lib.mkdir()
        gemini_dir, logs_dir = _setup_antigravity_dir(tmp_path)
        _write_transcript(
            logs_dir,
            [
                {
                    "step_index": 0,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "tool_calls": [
                        {
                            "name": "find_by_name",
                            "args": {"SearchDirectory": str(shared_lib), "Pattern": "*.py"},
                        }
                    ],
                },
                {
                    "step_index": 1,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "tool_calls": [
                        {"name": "list_dir", "args": {"DirectoryPath": str(shared_lib)}}
                    ],
                },
                _run_command_step(2, "npm test", app),
            ],
        )

        projects = GeminiScanner(gemini_dir=gemini_dir).discover_projects()

        assert [p.project_path for p in projects] == [app]

    def test_uses_most_frequent_cwd(self, tmp_path):
        app = tmp_path / "app"
        tests_dir = app / "tests"
        tests_dir.mkdir(parents=True)
        gemini_dir, logs_dir = _setup_antigravity_dir(tmp_path)
        _write_transcript(
            logs_dir,
            [
                _run_command_step(0, "pytest", tests_dir),
                _run_command_step(1, "git status", app),
                _run_command_step(2, "npm test", app),
            ],
        )

        projects = GeminiScanner(gemini_dir=gemini_dir).discover_projects()

        assert [p.project_path for p in projects] == [app]

    def test_workspace_text_in_tool_output_is_not_a_project(self, tmp_path):
        app = tmp_path / "app"
        other = tmp_path / "other"
        app.mkdir()
        other.mkdir()
        gemini_dir, logs_dir = _setup_antigravity_dir(tmp_path)
        _write_transcript(
            logs_dir,
            [
                {
                    "step_index": 0,
                    "source": "MODEL",
                    "type": "GENERIC",
                    "status": "DONE",
                    "content": f"Workspace: {other}\n{other} -> origin/main",
                },
                _run_command_step(1, "npm test", app),
            ],
        )

        projects = GeminiScanner(gemini_dir=gemini_dir).discover_projects()

        assert [p.project_path for p in projects] == [app]

    def test_cwd_inside_antigravity_data_dir_is_not_a_project(self, tmp_path):
        gemini_dir, logs_dir = _setup_antigravity_dir(tmp_path)
        scratch = logs_dir.parent.parent / "scratch"
        scratch.mkdir()
        _write_transcript(logs_dir, [_run_command_step(0, "python try.py", scratch)])

        projects = GeminiScanner(gemini_dir=gemini_dir).discover_projects()

        assert scratch not in [p.project_path for p in projects]

    def test_declared_workspace_inside_antigravity_data_dir_is_not_a_project(self, tmp_path):
        app = tmp_path / "app"
        app.mkdir()
        gemini_dir, logs_dir = _setup_antigravity_dir(tmp_path)
        scratch = logs_dir.parent.parent / "scratch"
        scratch.mkdir()
        _write_transcript(
            logs_dir,
            [
                {
                    "step_index": 0,
                    "source": "USER_EXPLICIT",
                    "type": "USER_INPUT",
                    "content": f"Workspace: {scratch}",
                },
                _run_command_step(1, "npm test", app),
            ],
        )

        projects = GeminiScanner(gemini_dir=gemini_dir).discover_projects()

        assert [p.project_path for p in projects] == [app]

    def _user_step(self, content: str) -> dict:
        return {
            "step_index": 0,
            "source": "USER_EXPLICIT",
            "type": "USER_INPUT",
            "content": content,
        }

    def _discover(self, tmp_path, content: str) -> tuple[list[Path], Path, Path]:
        app = tmp_path / "app"
        old = tmp_path / "old"
        app.mkdir()
        old.mkdir()
        gemini_dir, logs_dir = _setup_antigravity_dir(tmp_path)
        _write_transcript(
            logs_dir,
            [self._user_step(content.format(app=app, old=old)), _run_command_step(1, "ls", app)],
        )
        projects = GeminiScanner(gemini_dir=gemini_dir).discover_projects()
        return [p.project_path for p in projects], app, old

    def test_arrow_in_user_request_does_not_override_declared_workspace(self, tmp_path):
        app = tmp_path / "app"
        old = tmp_path / "old"
        app.mkdir()
        old.mkdir()
        gemini_dir, logs_dir = _setup_antigravity_dir(tmp_path)
        _write_transcript(
            logs_dir,
            [
                self._user_step(
                    f"Workspace: {app}\n<USER_REQUEST>Explain the move {old} -> new</USER_REQUEST>"
                ),
                _run_command_step(1, "ls", app),
            ],
        )

        [project] = GeminiScanner(gemini_dir=gemini_dir).discover_projects()

        assert project.project_path == app
        recs = [
            Recommendation(
                target=RecommendationTarget.CONTEXT_FILE,
                section="Commands",
                content="- Use pytest",
                confidence=0.9,
                evidence_count=2,
            )
        ]
        result = GeminiWriter().write(recs, project, dry_run=True)
        assert list(result.content_by_file) == [app / "GEMINI.md"]

    @pytest.mark.parametrize(
        "content",
        [
            "<USER_REQUEST>\nWorkspace: {old}\n</USER_REQUEST>",
            "<USER_REQUEST>Explain the move {old} -> new",
            "Explain the move {old} -> new",
            "Active workspaces:\nRun {old} -> output",
            "My Workspace: {old}",
        ],
        ids=["workspace-in-request", "unclosed-request", "untagged", "prose-in-block", "mid-line"],
    )
    def test_user_text_outside_declarations_is_not_a_workspace(self, tmp_path, content):
        paths, app, _ = self._discover(tmp_path, content)

        assert paths == [app]

    @pytest.mark.parametrize(
        "content",
        [
            "<USER_REQUEST>Explain the move {app} -> new</USER_REQUEST>\n"
            "Active workspaces:\n{old} -> Old\n",
            "The user has 1 active workspace:\r\n- {old} -> Old\r\n",
            "Active workspaces:\n\n{old} -> Old",
        ],
        ids=["after-request", "other-header-crlf-bullet", "blank-after-header"],
    )
    def test_workspace_mapping_line_wins_over_cwd(self, tmp_path, content):
        paths, _, old = self._discover(tmp_path, content)

        assert paths == [old]

    @pytest.mark.parametrize(
        ("mapping", "request_text"),
        [
            ('"{ws}" -> My App', ""),
            ("[{ws}] -> My App", ""),
            ("'{ws}' -> My App", ""),
            ("`{ws}` -> My App", ""),
            ('- "{ws}" -> My App', '<USER_REQUEST>\n"{other}" -> Other\n</USER_REQUEST>\n'),
            ("[{ws}] -> My App", "<USER_REQUEST>\n[{other}] -> Other\n</USER_REQUEST>\n"),
        ],
        ids=[
            "double-quoted",
            "bracketed",
            "single-quoted",
            "backticked",
            "quoted-bullet-after-request",
            "bracketed-after-request",
        ],
    )
    def test_wrapped_workspace_mapping_wins_over_subdirectory_cwd(
        self, tmp_path, mapping, request_text
    ):
        workspace = tmp_path / "my app"
        tests_dir = workspace / "tests"
        other = tmp_path / "other"
        tests_dir.mkdir(parents=True)
        other.mkdir()
        gemini_dir, logs_dir = _setup_antigravity_dir(tmp_path)
        content = request_text + "Active workspaces:\n" + mapping
        _write_transcript(
            logs_dir,
            [
                self._user_step(content.format(ws=workspace, other=other)),
                _run_command_step(1, "pytest", tests_dir),
            ],
        )

        projects = GeminiScanner(gemini_dir=gemini_dir).discover_projects()

        assert [p.project_path for p in projects] == [workspace]

    @pytest.mark.parametrize(
        ("dir_name", "declaration"),
        [
            ("app [dev]", 'Active workspaces:\n"{ws}" -> App'),
            ("app [dev]", "Active workspaces:\n{ws} -> App"),
            ("app [dev]", "Active workspaces:\n[{ws}] -> App"),
            ("app`", "Active workspaces:\n{ws} -> App"),
            ("app`", "Active workspaces:\n`{ws}` -> App"),
            ("app [dev]", "Workspace: {ws}"),
            ("app [dev]", 'Workspace: "{ws}"'),
            ("app`", "Workspace: {ws}"),
        ],
        ids=[
            "quoted-mapping-bracket-suffix",
            "bare-mapping-bracket-suffix",
            "bracketed-mapping-bracket-suffix",
            "bare-mapping-backtick-suffix",
            "backticked-mapping-backtick-suffix",
            "workspace-line-bracket-suffix",
            "quoted-workspace-line-bracket-suffix",
            "workspace-line-backtick-suffix",
        ],
    )
    def test_declared_workspace_keeps_literal_wrapper_suffix(self, tmp_path, dir_name, declaration):
        workspace = tmp_path / dir_name
        tests_dir = workspace / "tests"
        tests_dir.mkdir(parents=True)
        gemini_dir, logs_dir = _setup_antigravity_dir(tmp_path)
        _write_transcript(
            logs_dir,
            [
                self._user_step(declaration.format(ws=workspace)),
                _run_command_step(1, "pytest", tests_dir),
            ],
        )

        projects = GeminiScanner(gemini_dir=gemini_dir).discover_projects()

        assert [p.project_path for p in projects] == [workspace]

    @pytest.mark.parametrize("relative", [".", "src", "./src"])
    @pytest.mark.parametrize("declaration", [None, "Workspace: {path}", "{path} -> App"])
    def test_relative_path_stays_unmapped_in_unrelated_checkout(
        self, tmp_path, monkeypatch, relative, declaration
    ):
        checkout = tmp_path / "unrelated"
        (checkout / "src").mkdir(parents=True)
        monkeypatch.chdir(checkout)
        gemini_dir, logs_dir = _setup_antigravity_dir(tmp_path)
        steps = [_run_command_step(1, "pytest", relative)]
        if declaration:
            steps.insert(0, self._user_step(declaration.format(path=relative)))
        _write_transcript(logs_dir, steps)

        projects = GeminiScanner(gemini_dir=gemini_dir).discover_projects()

        assert [p.project_path for p in projects] == [gemini_dir]

    def test_absolute_cwd_wins_over_relative_declaration_and_cwd(self, tmp_path, monkeypatch):
        checkout = tmp_path / "unrelated"
        app = tmp_path / "app"
        checkout.mkdir()
        app.mkdir()
        monkeypatch.chdir(checkout)
        gemini_dir, logs_dir = _setup_antigravity_dir(tmp_path)
        _write_transcript(
            logs_dir,
            [
                self._user_step("Workspace: ."),
                _run_command_step(1, "pytest", "."),
                _run_command_step(2, "pytest", "."),
                _run_command_step(3, "pytest", app),
            ],
        )

        projects = GeminiScanner(gemini_dir=gemini_dir).discover_projects()

        assert [p.project_path for p in projects] == [app]

    def test_declared_file_is_not_a_workspace(self, tmp_path):
        app = tmp_path / "app"
        app.mkdir()
        notes = app / "notes.txt"
        notes.write_text("x", encoding="utf-8")
        gemini_dir, logs_dir = _setup_antigravity_dir(tmp_path)
        _write_transcript(
            logs_dir,
            [self._user_step(f"Workspace: {notes}"), _run_command_step(1, "pytest", app)],
        )

        projects = GeminiScanner(gemini_dir=gemini_dir).discover_projects()

        assert [p.project_path for p in projects] == [app]


class TestAntigravityUnmappedTranscripts:
    def test_pathless_transcripts_are_kept_out_of_mapped_projects(self, tmp_path):
        app = tmp_path / "app"
        app.mkdir()
        gemini_dir, mapped_logs = _setup_antigravity_dir(tmp_path, "antigravity-cli", "conv-app")
        _write_transcript(
            mapped_logs,
            [
                _run_command_step(0, "npm test", app),
                {"step_index": 1, "source": "MODEL", "type": "RUN_COMMAND", "content": "ok"},
            ],
        )
        for app_type, conv_id in (("antigravity-cli", "conv-free"), ("antigravity-ide", "conv-q")):
            _, logs_dir = _setup_antigravity_dir(tmp_path, app_type, conv_id)
            _write_transcript(
                logs_dir,
                [
                    {
                        "step_index": 0,
                        "source": "MODEL",
                        "type": "PLANNER_RESPONSE",
                        "tool_calls": [{"name": "read_url_content", "args": {"Url": "https://x"}}],
                    },
                    {"step_index": 1, "source": "MODEL", "type": "GENERIC", "content": "page"},
                ],
            )

        scanner = GeminiScanner(gemini_dir=gemini_dir)
        projects = {p.project_path: p for p in scanner.discover_projects()}

        assert set(projects) == {app, gemini_dir}
        assert [s.session_id for s in scanner.scan_project(projects[app])] == [
            "antigravity-cli_conv-app"
        ]
        assert sorted(s.session_id for s in scanner.scan_project(projects[gemini_dir])) == [
            "antigravity-cli_conv-free",
            "antigravity-ide_conv-q",
        ]


class TestAntigravityToolArguments:
    def test_arguments_are_aliased_to_the_shared_schema(self, tmp_path):
        app = tmp_path / "app"
        app.mkdir()
        gemini_dir, logs_dir = _setup_antigravity_dir(tmp_path)
        _write_transcript(
            logs_dir,
            [
                _run_command_step(0, "npm test", app),
                {"step_index": 1, "source": "MODEL", "type": "RUN_COMMAND", "content": "ok"},
                {
                    "step_index": 2,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "tool_calls": [{"name": "view_file", "args": {"AbsolutePath": "/src/a.py"}}],
                },
            ],
        )

        scanner = GeminiScanner(gemini_dir=gemini_dir)
        [session] = scanner.scan_project(scanner.discover_projects()[0])

        run, view = session.tool_calls
        assert run.input_summary == "npm test"
        assert run.input_data["CommandLine"] == "npm test"
        assert view.input_summary == "/src/a.py"


class TestGeminiContextFileDefault:
    def test_gemini_only_project_keeps_gemini_md_default(self, tmp_path):
        project_dir = tmp_path / "app"
        project_dir.mkdir()
        (project_dir / "AGENTS.md").write_text("# Codex rules")
        gemini_dir, chats_dir = _setup_gemini_dir(tmp_path)
        _write_jsonl_session(
            chats_dir,
            [
                {"type": "session_metadata", "id": "s1", "cwd": str(project_dir)},
                {"type": "user", "parts": [{"text": "hi"}]},
            ],
        )

        [project] = GeminiScanner(gemini_dir=gemini_dir).discover_projects()

        assert project.context_file is None
        recs = [
            Recommendation(
                target=RecommendationTarget.CONTEXT_FILE,
                section="Commands",
                content="- Use pytest",
                confidence=0.9,
                evidence_count=2,
            )
        ]
        result = GeminiWriter().write(recs, project, dry_run=True)
        assert [p.name for p in result.content_by_file] == ["GEMINI.md"]


class TestAntigravityResultStatus:
    def _scan(self, tmp_path, call: dict, result_step: dict):
        app = tmp_path / "app"
        app.mkdir()
        gemini_dir, logs_dir = _setup_antigravity_dir(tmp_path)
        planner = {
            "step_index": 0,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "tool_calls": [{"name": call["name"], "args": {**call["args"], "Cwd": str(app)}}],
        }
        _write_transcript(logs_dir, [planner, result_step])
        scanner = GeminiScanner(gemini_dir=gemini_dir)
        [session] = scanner.scan_project(scanner.discover_projects()[0])
        [tc] = session.tool_calls
        return tc

    def test_successful_file_read_with_error_text_is_not_a_failure(self, tmp_path):
        tc = self._scan(
            tmp_path,
            {"name": "view_file", "args": {"AbsolutePath": "/src/test_a.py"}},
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "GENERIC",
                "status": "DONE",
                "content": "assert message == 'Permission denied'",
            },
        )
        assert tc.is_error is False

    def test_failed_file_read_status_is_still_a_failure(self, tmp_path):
        tc = self._scan(
            tmp_path,
            {"name": "view_file", "args": {"AbsolutePath": "/src/missing.py"}},
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "GENERIC",
                "status": "ERROR",
                "content": "file not found",
            },
        )
        assert tc.is_error is True

    def test_shell_output_error_text_is_still_a_failure(self, tmp_path):
        tc = self._scan(
            tmp_path,
            {"name": "run_command", "args": {"CommandLine": "cat x"}},
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "RUN_COMMAND",
                "status": "DONE",
                "content": "cat: x: Permission denied",
            },
        )
        assert tc.is_error is True


class TestAntigravityLoopIdentity:
    def _sessions(self, tmp_path, cwds: list[str]):
        app = tmp_path / "app"
        app.mkdir()
        gemini_dir, logs_dir = _setup_antigravity_dir(tmp_path)
        steps: list[dict] = []
        for i, cwd in enumerate(cwds):
            steps.append(_run_command_step(2 * i, "npm test", Path(cwd)))
            steps.append(
                {"step_index": 2 * i + 1, "source": "MODEL", "type": "RUN_COMMAND", "content": "ok"}
            )
        _write_transcript(logs_dir, steps)
        scanner = GeminiScanner(gemini_dir=gemini_dir)
        return scanner.scan_project(scanner.discover_projects()[0])

    def test_same_command_in_different_directories_is_not_a_loop(self, tmp_path):
        dirs = []
        for name in ("api", "web", "worker"):
            d = tmp_path / name
            d.mkdir()
            dirs.append(str(d))

        assert detect_loops(self._sessions(tmp_path, dirs)) == []

    def test_same_command_in_same_directory_is_a_loop(self, tmp_path):
        d = tmp_path / "api"
        d.mkdir()

        loops = detect_loops(self._sessions(tmp_path, [str(d)] * 3))

        assert [loop.count for loop in loops] == [3]


class TestShellLoopDirectoryIdentity:
    def _calls(self, cwds: list[str]) -> list:
        from headroom.learn.models import ErrorCategory, ToolCall

        return [
            ToolCall(
                name="Bash",
                tool_call_id=f"c{i}",
                input_data={"command": "npm test", "cwd": cwd},
                output="x" * 4000,
                is_error=False,
                error_category=ErrorCategory.UNKNOWN,
                msg_index=i,
            )
            for i, cwd in enumerate(cwds)
        ]

    def test_directories_differing_only_by_case_are_not_merged(self):
        from headroom.learn.models import SessionData

        calls = self._calls(["/work/repo/API", "/work/repo/API", "/work/repo/api"])

        loops = detect_loops([SessionData(session_id="s", tool_calls=calls, events=[])])

        assert [loop.count for loop in loops] == []

    def test_signature_stays_command_only_so_rule_weighting_still_matches(self):
        from headroom.learn.loops import apply_loop_weighting
        from headroom.learn.models import SessionData

        calls = self._calls(["/home/alice/src/monorepo/backend"] * 3)
        loops = detect_loops([SessionData(session_id="s", tool_calls=calls, events=[])])
        rec = Recommendation(
            target=RecommendationTarget.CONTEXT_FILE,
            section="Commands",
            content="Avoid rerunning npm test before changing the implementation",
            confidence=0.9,
            evidence_count=3,
            estimated_tokens_saved=1,
        )

        apply_loop_weighting([rec], loops)

        assert "monorepo" not in loops[0].signature
        assert rec.estimated_tokens_saved >= loops[0].wasted_tokens
