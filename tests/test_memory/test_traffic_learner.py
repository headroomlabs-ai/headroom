"""Tests for the Traffic Pattern Learner.

Tests pattern extraction from proxy traffic without requiring
a real memory backend.
"""

from __future__ import annotations

import asyncio
import threading
from datetime import datetime, timedelta, timezone

import pytest

from headroom.memory.traffic_learner import (
    ExtractedPattern,
    PatternCategory,
    TrafficLearner,
    _bash_binaries_match,
    _bash_first_binary,
    _commands_related_as_retry,
    _drop_contradictions,
    _levenshtein,
    _load_persisted_patterns_from_sqlite,
    _normalize_bash_for_hash,
    _parse_iso_timestamp,
    _paths_related_as_typo,
    _patterns_to_recommendations,
    _project_for_pattern,
    _refine_error_recovery,
)

UTC = timezone.utc

# =============================================================================
# Error Classification Tests
# =============================================================================


class TestErrorClassification:
    """The learner classifies tool output with the shared learn classifier."""

    @pytest.fixture
    def learner(self):
        return TrafficLearner(backend=None, user_id="test-user", min_evidence=1)

    @staticmethod
    def _openai_result(learner: TrafficLearner, output: str) -> dict:
        messages = [
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "shell", "arguments": '{"command": "ls"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": output},
        ]
        return learner.extract_tool_results_from_openai_messages(messages)[0]

    @pytest.mark.parametrize(
        ("output", "is_error"),
        [
            # Successful shell commands from Codex/Grok/opencode end in "exit code 0".
            ("Process exited with exit code 0\nall tests passed", False),
            ("README.md\nsrc\nexit code 0", False),
            # Nonzero exit codes and other exit-failure wording.
            ("Exit code: 1\nWall time: 0.2s\nOutput:\nfail", True),
            ("exit code 2", True),
            ("Command failed with non-zero status 1", True),
            ("process exited with status 1", True),
            ("x" * 1500 + "\nexit code 3", True),
            ("command terminated\nexit code -9", True),
            ("Process exited with exit code -1", True),
            # A zero wrapper status must not hide a separate failure.
            ("worker exited with signal 9\nexit code 0", True),
            ("child exit code 2\nwrapper exit code 0", True),
            ("python train.py\nKilled\n", True),
            # A successful command may print the word; exit code 0 then wins.
            ("grep result:\nKilled\nexit code 0", False),
            ("task killed by signal SIGKILL\nexit code 0", True),
            # A bare Killed is an error even below the short-content cut-off,
            # but a reported zero status wins over a printed "Killed".
            ("Killed", True),
            ("Killed\nexit code 0", False),
            # The wrapper's zero status belongs to its own line.
            ("worker exited with an error\nwrapper exit code 0", True),
            # One status phrase wrapped across lines is still one zero status.
            ("Process exited with\nexit code 0", False),
            ("Killed: 9", True),
            # Case-insensitive signals the shared is_error_content would miss.
            ("zsh: no such file or directory: ./run.sh", True),
            ("fatal: path 'x' does not exist in 'HEAD'", True),
            ("open /etc/shadow: permission denied", True),
            ("EACCES: permission denied, open '/x'", True),
            ("Operation not permitted (EPERM) on /x", True),
            ("File content exceeds maximum allowed tokens limit (25000)", True),
            ("file is too large to read", True),
            ("Exception: something broke badly", True),
            ("context deadline exceeded while dialing", True),
            ("x" * 1500 + "\nTraceback (most recent call last):\nValueError: late", True),
            # Signals the old detector already caught.
            ("No such file or directory: foo.py", True),
            ("ModuleNotFoundError: No module named 'foo'", True),
            ("zsh: command not found: ruff", True),
            ("Tool call auto-denied by policy", True),
            ("IndentationError: unexpected indent here", True),
            ("TimeoutError: deadline exceeded after 30s", True),
            ("Command timed out after 120s", True),
            ("BUILD FAILED in 3s", True),
            # Not errors.
            ("All tests passed, everything is fine", False),
            ("2 failed, 10 passed in 1.2s", False),
            ("Checked 4 files, no errors found in output", False),
            ("short", False),
            ("", False),
        ],
    )
    def test_error_detection(self, learner: TrafficLearner, output: str, is_error: bool):
        assert self._openai_result(learner, output)["is_error"] is is_error

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("output", "category"),
        [
            ("No such file or directory: foo.py", "file_not_found"),
            ("zsh: command not found: ruff", "command_not_found"),
            ("ModuleNotFoundError: No module named 'foo'", "module_not_found"),
            ("Permission denied: /etc/shadow", "permission_denied"),
            ("TimeoutError: deadline exceeded after 30s", "timeout"),
            ("ConnectionError: [Errno 111] Connection refused", "connection_error"),
            ("task killed by signal SIGKILL", "exit_code"),
            ("python train.py\nKilled", "exit_code"),
            ("Killed: 9", "exit_code"),
        ],
    )
    async def test_error_category_recorded(
        self, learner: TrafficLearner, output: str, category: str
    ):
        await learner.on_tool_result(
            tool_name="Bash", tool_input={"command": "x"}, tool_output=output, is_error=True
        )
        assert learner._tool_history[-1]["error_category"] == category

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("output", "is_error", "category"),
        [
            ("Killed", True, "exit_code"),
            ("worker exited with an error\nwrapper exit code 0", True, "exit_code"),
            ("Killed\nexit code 0", False, None),
            ("README.md\nsrc\nexit code 0", False, None),
            ("worker killed by signal SIGKILL\nwrapper exit code 0", True, "exit_code"),
            ("command terminated\nexit code -9", True, "exit_code"),
        ],
    )
    async def test_openai_result_recorded_through_on_tool_result(
        self, learner: TrafficLearner, output: str, is_error: bool, category: str | None
    ):
        """End to end: the OpenAI extractor's verdict is what on_tool_result records."""
        result = self._openai_result(learner, output)
        await learner.on_tool_result(
            tool_name=result["tool_name"],
            tool_input=result["input"],
            tool_output=result["output"],
            is_error=result["is_error"],
        )
        recorded = learner._tool_history[-1]
        assert recorded["is_error"] is is_error
        assert recorded["error_category"] == category

    @pytest.mark.asyncio
    async def test_success_has_no_error_category(self, learner: TrafficLearner):
        await learner.on_tool_result(
            tool_name="Bash",
            tool_input={"command": "x"},
            tool_output="Everything is fine, tests passed!",
            is_error=False,
        )
        assert learner._tool_history[-1]["error_category"] is None


# =============================================================================
# Recovery-pair relatedness heuristics
# =============================================================================


class TestPathsRelatedAsTypo:
    def test_identical_basename_different_dir_is_typo(self):
        # Same file in two locations — common path-typo case.
        assert _paths_related_as_typo("/a/state.rs", "/b/state.rs")

    def test_close_basename_is_typo(self):
        assert _paths_related_as_typo("/a/staet.rs", "/a/state.rs")
        assert _paths_related_as_typo("/a/App.tsx", "/a/app.tsx")

    def test_unrelated_files_in_same_dir_rejected(self):
        # The motivating bug: state.rs and lib.rs are unrelated files,
        # not typos, and should never be paired into a recovery rule.
        assert not _paths_related_as_typo("/src-tauri/src/state.rs", "/src-tauri/src/lib.rs")
        assert not _paths_related_as_typo("/x/models.py", "/x/views.py")

    def test_empty_or_equal_paths_rejected(self):
        assert not _paths_related_as_typo("", "/a/x")
        assert not _paths_related_as_typo("/a/x", "")
        assert not _paths_related_as_typo("/a/x", "/a/x")


class TestCommandsRelatedAsRetry:
    def test_python_to_python3_is_retry(self):
        assert _commands_related_as_retry("python test.py", "python3 test.py")

    def test_path_prefixed_binary_is_retry(self):
        assert _commands_related_as_retry("ruff check .", ".venv/bin/ruff check .")

    def test_extra_flag_is_retry(self):
        assert _commands_related_as_retry("cargo build", "cargo build --release")

    def test_different_binaries_rejected(self):
        assert not _commands_related_as_retry("grep -n foo bar.rs", "find . -name foo")

    def test_same_binary_unrelated_args_rejected(self):
        # The motivating bug: two grep calls sharing nothing but the
        # binary should not pair up. Different needles, different files.
        failed = (
            'grep -nE "smoke|HEADROOM_SMOKE_TEST_TIMEOUT|smoke_test" '
            "/Users/x/src-tauri/src/tool_manager.rs 2>&1 | head -20"
        )
        success = (
            'grep -nE "fn hf_hub_cache_dir|HF_HOME|HUGGINGFACE_HUB_CACHE" '
            "/Users/x/src-tauri/src/state.rs 2>&1 | head -10"
        )
        assert not _commands_related_as_retry(failed, success)

    def test_shared_cd_prefix_alone_is_not_retry(self):
        # Agents prefix most commands with the same `cd <repo> &&`; that shared
        # prefix used to satisfy both the binary and the token-overlap checks.
        cd = 'cd "C:\\Users\\dev\\my-project" && '
        assert not _commands_related_as_retry(
            cd + "npx vitest run src/form.test.tsx", cd + "git add -A && git commit -F -"
        )
        assert not _commands_related_as_retry(
            "cd /home/dev/my-project && sed -n '90,130p' app/actions.ts",
            "cd /home/dev/my-project && cat components/icons.ts",
        )

    def test_cd_prefixed_retry_still_matches(self):
        assert _commands_related_as_retry(
            "cd /home/dev/proj && cargo build", "cd /home/dev/proj && cargo build --release"
        )

    def test_empty_or_equal_commands_rejected(self):
        assert not _commands_related_as_retry("", "ls")
        assert not _commands_related_as_retry("ls", "")
        assert not _commands_related_as_retry("ls", "ls")


class TestDropContradictions:
    def _read_recovery(self, failed: str, success: str) -> ExtractedPattern:
        return ExtractedPattern(
            category=PatternCategory.ERROR_RECOVERY,
            content=f"File `{failed}` does not exist. The correct path is `{success}`.",
            importance=0.7,
            entity_refs=[success],
            metadata={"error_category": "file_not_found", "failed_path": failed},
            evidence_count=5,
        )

    def test_drops_inverse_pairs(self):
        a_to_b = self._read_recovery("/x/a.rs", "/x/b.rs")
        b_to_a = self._read_recovery("/x/b.rs", "/x/a.rs")
        keep = self._read_recovery("/x/c.rs", "/x/d.rs")
        cleaned = _drop_contradictions([a_to_b, b_to_a, keep])
        assert keep in cleaned
        assert a_to_b not in cleaned
        assert b_to_a not in cleaned

    def test_passthrough_when_no_inverse(self):
        a_to_b = self._read_recovery("/x/a.rs", "/x/b.rs")
        cleaned = _drop_contradictions([a_to_b])
        assert cleaned == [a_to_b]

    def test_only_filters_error_recovery_category(self):
        env_pattern = ExtractedPattern(
            category=PatternCategory.ENVIRONMENT,
            content="File `x` does not exist. The correct path is `y`.",  # text alone
            importance=0.5,
            evidence_count=5,
        )
        cleaned = _drop_contradictions([env_pattern])
        assert cleaned == [env_pattern]

    def test_skips_error_recovery_with_non_canonical_content(self):
        """Bash recoveries don't match the Read regex; skip without crashing."""
        bash_pattern = ExtractedPattern(
            category=PatternCategory.ERROR_RECOVERY,
            content="Command `foo` fails (exit_code). Use `bar` instead.",
            importance=0.7,
            evidence_count=5,
        )
        cleaned = _drop_contradictions([bash_pattern])
        assert cleaned == [bash_pattern]


# =============================================================================
# Helper edge cases (branch coverage)
# =============================================================================


class TestLevenshtein:
    def test_equal_returns_zero(self):
        assert _levenshtein("abc", "abc") == 0

    def test_empty_a_returns_len_b(self):
        assert _levenshtein("", "abc") == 3

    def test_empty_b_returns_len_a(self):
        assert _levenshtein("abc", "") == 3

    def test_swap_when_a_longer(self):
        # Triggers the `len(a) > len(b)` swap branch.
        assert _levenshtein("abcdef", "abc") == 3

    def test_simple_substitution(self):
        assert _levenshtein("kitten", "sitting") == 3


class TestBashFirstBinary:
    def test_empty_returns_none(self):
        assert _bash_first_binary("") is None
        assert _bash_first_binary("   ") is None

    def test_strips_source_venv_prefix(self):
        assert _bash_first_binary("source .venv/bin/activate && pytest -x") == "pytest"

    def test_skips_env_var_assignments(self):
        assert _bash_first_binary("FOO=bar BAZ=qux python script.py") == "python"

    def test_returns_first_token_otherwise(self):
        assert _bash_first_binary("cargo test --release") == "cargo"


class TestBashBinariesMatch:
    def test_equal_strings_match(self):
        # Direct equality short-circuit; not exercised by the typical retry flow.
        assert _bash_binaries_match("cargo", "cargo")

    def test_basename_match_across_paths(self):
        assert _bash_binaries_match("ruff", ".venv/bin/ruff")
        assert _bash_binaries_match("/usr/bin/python3", "python3")

    def test_prefix_version_match(self):
        assert _bash_binaries_match("python", "python3")

    def test_unrelated_binaries_do_not_match(self):
        assert not _bash_binaries_match("grep", "find")


class TestPathsRelatedAsTypoEdgeCases:
    def test_root_paths_rejected(self):
        # After basename strip both sides become empty.
        assert not _paths_related_as_typo("/", "/")


class TestCommandsRelatedAsRetrySubstantiveToken:
    def test_substantive_token_beats_distance(self):
        # Edit distance is too high to pass the 40% gate, but both commands
        # share the substantive token "headroom-config", so the token-overlap
        # path accepts the pair.
        failed = "python -m foo --headroom-config=/etc/h.toml"
        success = "python -m bar --headroom-config=/etc/h.toml --extra"
        assert _commands_related_as_retry(failed, success)


# =============================================================================
# Traffic Learner Core Tests
# =============================================================================


class TestTrafficLearner:
    @pytest.fixture
    def learner(self):
        """Create a learner with low evidence threshold for testing."""
        return TrafficLearner(
            backend=None,
            user_id="test-user",
            min_evidence=1,  # Save on first sighting for tests
        )

    @pytest.mark.asyncio
    async def test_error_recovery_bash(self, learner: TrafficLearner):
        """Test error→recovery pattern extraction for Bash commands."""
        # First: a failed command
        await learner.on_tool_result(
            tool_name="Bash",
            tool_input={"command": "ruff check ."},
            tool_output="zsh: command not found: ruff",
            is_error=True,
        )

        # Then: the recovery
        await learner.on_tool_result(
            tool_name="Bash",
            tool_input={"command": "source .venv/bin/activate && ruff check ."},
            tool_output="All checks passed!",
            is_error=False,
        )

        stats = learner.get_stats()
        assert stats["patterns_extracted"] >= 1
        assert stats["requests_processed"] == 2

    @pytest.mark.asyncio
    async def test_error_recovery_read(self, learner: TrafficLearner):
        """Test error→recovery for Read tool (wrong path → correct path)."""
        await learner.on_tool_result(
            tool_name="Read",
            tool_input={"file_path": "/src/old_module.py"},
            tool_output="No such file or directory: /src/old_module.py",
            is_error=True,
        )

        await learner.on_tool_result(
            tool_name="Read",
            tool_input={"file_path": "/src/new_module.py"},
            tool_output="# Module content here\nclass Foo: pass",
            is_error=False,
        )

        stats = learner.get_stats()
        assert stats["patterns_extracted"] >= 1

    @pytest.mark.asyncio
    async def test_environment_venv_detection(self, learner: TrafficLearner):
        """Test detection of virtual environment activation patterns."""
        await learner.on_tool_result(
            tool_name="Bash",
            tool_input={"command": "source /project/.venv/bin/activate && pytest"},
            tool_output="5 passed in 2.1s",
            is_error=False,
        )

        stats = learner.get_stats()
        assert stats["patterns_extracted"] >= 1

    @pytest.mark.asyncio
    async def test_preference_extraction(self, learner: TrafficLearner):
        """Test extraction of user preference signals."""
        await learner.on_messages(
            [
                {"role": "user", "content": "don't use git push, I'll push manually"},
            ]
        )

        stats = learner.get_stats()
        assert stats["patterns_extracted"] >= 1

    @pytest.mark.asyncio
    async def test_preference_from_content_blocks(self, learner: TrafficLearner):
        """Test preference extraction from Anthropic content block format."""
        await learner.on_messages(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "stop running the full test suite without asking"},
                    ],
                },
            ]
        )

        stats = learner.get_stats()
        assert stats["patterns_extracted"] >= 1

    @pytest.mark.asyncio
    async def test_evidence_accumulation(self):
        """Test that patterns need min_evidence before saving."""
        learner = TrafficLearner(backend=None, min_evidence=3)

        # Same error→recovery pattern 3 times
        for _ in range(3):
            await learner.on_tool_result(
                tool_name="Bash",
                tool_input={"command": "python test.py"},
                tool_output="command not found: python",
                is_error=True,
            )
            await learner.on_tool_result(
                tool_name="Bash",
                tool_input={"command": "python3 test.py"},
                tool_output="OK",
                is_error=False,
            )

        stats = learner.get_stats()
        assert stats["patterns_extracted"] >= 3

    def test_pending_accumulator_is_bounded(self):
        """One-off patterns that never reach ``min_evidence`` must not grow the
        pending ``_pattern_counts`` accumulator without bound — the sibling
        ``_saved_hashes`` is already trimmed to ``dedup_window`` and this one was
        missed, so a long-lived proxy leaked memory across varied traffic. It is
        now LRU-capped at ``max_pending_patterns``.

        Sync test (drives the async accumulate via ``asyncio.run``) so it runs
        without the pytest-asyncio plugin.
        """
        import asyncio

        learner = TrafficLearner(backend=None, min_evidence=5, max_pending_patterns=8)

        async def feed_one_offs() -> None:
            for i in range(500):
                await learner._accumulate(
                    ExtractedPattern(
                        category=PatternCategory.PREFERENCE,
                        content=f"one-off pattern number {i}",
                        importance=0.5,
                    )
                )

        asyncio.run(feed_one_offs())
        assert len(learner._pattern_counts) <= 8  # capped, not 500

    @pytest.mark.asyncio
    async def test_extract_tool_results_from_messages(self, learner: TrafficLearner):
        """Test extraction of tool results from Anthropic message format."""
        messages = [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu_1",
                        "name": "Bash",
                        "input": {"command": "ls"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu_1",
                        "content": [{"type": "text", "text": "file1.py\nfile2.py"}],
                    }
                ],
            },
        ]

        results = learner.extract_tool_results_from_messages(messages)
        assert len(results) == 1
        assert results[0]["tool_name"] == "Bash"
        assert "file1.py" in results[0]["output"]
        assert not results[0]["is_error"]

    def test_extract_tool_results_from_openai_messages(self, learner: TrafficLearner):
        """OpenAI chat/completions tool results: assistant tool_calls + role:tool.

        Regression for the chat-path portion of #2060 — the extractor must
        resolve the tool name from the assistant ``tool_calls`` id map, parse the
        ``arguments`` JSON string into a dict (so downstream ``input.get(...)``
        works), join list content, and sniff errors from the output.
        """
        messages = [
            {"role": "user", "content": "run the tests"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": '{"command": "pytest -q"}'},
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"file_path": "/a/b.py"}'},
                    },
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "Traceback (most recent call last):\nModuleNotFoundError: No module named x",
            },
            {
                "role": "tool",
                "tool_call_id": "call_2",
                "content": [{"type": "text", "text": "file body"}],
            },
        ]

        results = learner.extract_tool_results_from_openai_messages(messages)
        assert len(results) == 2

        by_name = {r["tool_name"]: r for r in results}
        assert by_name["bash"]["input"] == {"command": "pytest -q"}  # parsed to dict
        assert by_name["bash"]["input"].get("command") == "pytest -q"  # downstream .get works
        assert by_name["bash"]["is_error"] is True

        assert by_name["read_file"]["input"] == {"file_path": "/a/b.py"}
        assert by_name["read_file"]["output"] == "file body"  # list content joined
        assert by_name["read_file"]["is_error"] is False

    def test_extract_openai_tool_results_handles_malformed_and_orphans(
        self, learner: TrafficLearner
    ):
        """Malformed arguments become an empty dict; an unmatched tool_call_id
        yields ``unknown`` — neither raises, so on_tool_result stays safe."""
        messages = [
            {
                "role": "assistant",
                "tool_calls": [{"id": "c1", "function": {"name": "grep", "arguments": "not json"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            {"role": "tool", "tool_call_id": "missing", "content": "orphan"},
        ]

        results = learner.extract_tool_results_from_openai_messages(messages)
        assert results[0]["tool_name"] == "grep"
        assert results[0]["input"] == {}
        assert results[1]["tool_name"] == "unknown"
        assert results[1]["input"] == {}

    def test_extract_openai_tool_results_empty_without_tool_messages(self, learner: TrafficLearner):
        assert (
            learner.extract_tool_results_from_openai_messages([{"role": "user", "content": "hi"}])
            == []
        )

    @pytest.mark.asyncio
    async def test_tool_history_bounded(self, learner: TrafficLearner):
        """Test that tool history stays within max_history."""
        for i in range(30):
            await learner.on_tool_result(
                tool_name="Read",
                tool_input={"file_path": f"/file{i}.py"},
                tool_output=f"content {i}",
                is_error=False,
            )

        assert len(learner._tool_history) <= learner._max_history

    @pytest.mark.asyncio
    async def test_no_pattern_from_success_only(self, learner: TrafficLearner):
        """Test that success without prior error doesn't generate error_recovery pattern."""
        await learner.on_tool_result(
            tool_name="Bash",
            tool_input={"command": "echo hello"},
            tool_output="hello",
            is_error=False,
        )

        stats = learner.get_stats()
        # Only environment patterns possible, no error_recovery
        assert stats["requests_processed"] == 1


# =============================================================================
# Pattern Model Tests
# =============================================================================


class TestExtractedPattern:
    def test_content_hash_deterministic(self):
        p1 = ExtractedPattern(
            category=PatternCategory.ENVIRONMENT,
            content="Use venv",
            importance=0.5,
        )
        p2 = ExtractedPattern(
            category=PatternCategory.ENVIRONMENT,
            content="Use venv",
            importance=0.8,  # Different importance, same hash
        )
        assert p1.content_hash == p2.content_hash

    def test_different_content_different_hash(self):
        p1 = ExtractedPattern(
            category=PatternCategory.ENVIRONMENT,
            content="Use venv",
            importance=0.5,
        )
        p2 = ExtractedPattern(
            category=PatternCategory.ENVIRONMENT,
            content="Use conda",
            importance=0.5,
        )
        assert p1.content_hash != p2.content_hash


# =============================================================================
# Project Routing
# =============================================================================


class TestProjectForPattern:
    def _project(self, path: str):
        from pathlib import Path as _P

        from headroom.learn.models import ProjectInfo

        p = _P(path)
        return ProjectInfo(name=p.name, project_path=p, data_path=p)

    def test_matches_longest_root(self):
        proj_a = self._project("/x/a")
        proj_b = self._project("/x/a/b")
        pattern = ExtractedPattern(
            category=PatternCategory.ERROR_RECOVERY,
            content="File `/x/a/b/foo.py` does not exist.",
            importance=0.5,
        )
        result = _project_for_pattern(pattern, [proj_a, proj_b])
        assert result is proj_b

    def test_returns_none_for_unanchored(self):
        proj_a = self._project("/x/a")
        pattern = ExtractedPattern(
            category=PatternCategory.PREFERENCE,
            content="User preference: use terse responses",
            importance=0.7,
        )
        assert _project_for_pattern(pattern, [proj_a]) is None

    def test_matches_via_entity_refs(self):
        proj = self._project("/x/a")
        pattern = ExtractedPattern(
            category=PatternCategory.ERROR_RECOVERY,
            content="Command failed.",
            importance=0.5,
            entity_refs=["/x/a/tool.py"],
        )
        assert _project_for_pattern(pattern, [proj]) is proj

    def test_windows_root_with_trailing_backslash_matches_child_path(self):
        proj = self._project(r"C:\Users\john.doe\repo\\")
        pattern = ExtractedPattern(
            category=PatternCategory.ERROR_RECOVERY,
            content=r"File `C:\Users\john.doe\repo\src\main.py` does not exist.",
            importance=0.5,
        )

        assert _project_for_pattern(pattern, [proj]) is proj

    def test_no_false_match_on_prefix_boundary(self):
        # /x/ab should not match a project rooted at /x/a
        proj_a = self._project("/x/a")
        pattern = ExtractedPattern(
            category=PatternCategory.ERROR_RECOVERY,
            content="File `/x/ab/foo.py` does not exist.",
            importance=0.5,
        )
        assert _project_for_pattern(pattern, [proj_a]) is None


# =============================================================================
# Persisted-pattern loading from memory.db
# =============================================================================


class TestLoadPersistedPatterns:
    def _make_db(self, tmp_path, rows: list[dict]):
        import json as _json
        import sqlite3 as _sql

        db = tmp_path / "memory.db"
        conn = _sql.connect(db)
        conn.execute(
            "CREATE TABLE memories ("
            "id TEXT PRIMARY KEY, content TEXT NOT NULL, "
            "user_id TEXT NOT NULL DEFAULT 'default', "
            "metadata TEXT NOT NULL DEFAULT '{}', "
            "entity_refs TEXT NOT NULL DEFAULT '[]', "
            "importance REAL NOT NULL DEFAULT 0.5, "
            "created_at TEXT)"
        )
        for i, r in enumerate(rows):
            conn.execute(
                "INSERT INTO memories "
                "(id, content, metadata, entity_refs, importance, created_at) "
                "VALUES (?,?,?,?,?,?)",
                (
                    str(i),
                    r["content"],
                    _json.dumps(r.get("metadata", {})),
                    _json.dumps(r.get("entity_refs", [])),
                    r.get("importance", 0.5),
                    r.get("created_at"),
                ),
            )
        conn.commit()
        conn.close()
        return db

    def test_dedupes_by_content_and_sums_evidence(self, tmp_path):
        db = self._make_db(
            tmp_path,
            [
                {
                    "content": "Command `foo` fails.",
                    "metadata": {
                        "source": "traffic_learner",
                        "category": "error_recovery",
                        "evidence_count": 2,
                    },
                },
                {
                    "content": "Command `foo` fails.",
                    "metadata": {
                        "source": "traffic_learner",
                        "category": "error_recovery",
                        "evidence_count": 3,
                    },
                },
            ],
        )
        patterns = _load_persisted_patterns_from_sqlite(db, "default")
        assert len(patterns) == 1
        assert patterns[0].evidence_count == 5
        assert patterns[0].category == PatternCategory.ERROR_RECOVERY

    def test_skips_non_traffic_rows(self, tmp_path):
        db = self._make_db(
            tmp_path,
            [
                {
                    "content": "Something else",
                    "metadata": {"source": "other"},
                },
                {
                    "content": "From traffic",
                    "metadata": {
                        "source": "traffic_learner",
                        "category": "environment",
                    },
                },
            ],
        )
        patterns = _load_persisted_patterns_from_sqlite(db, "default")
        assert len(patterns) == 1
        assert patterns[0].content == "From traffic"

    def test_reads_importance_column(self, tmp_path):
        db = self._make_db(
            tmp_path,
            [
                {
                    "content": "High-importance pattern",
                    "metadata": {
                        "source": "traffic_learner",
                        "category": "environment",
                    },
                    "importance": 0.85,
                },
            ],
        )
        patterns = _load_persisted_patterns_from_sqlite(db, "default")
        assert len(patterns) == 1
        assert patterns[0].importance == 0.85

    def test_skips_unknown_category(self, tmp_path):
        db = self._make_db(
            tmp_path,
            [
                {
                    "content": "X",
                    "metadata": {"source": "traffic_learner", "category": "bogus"},
                },
            ],
        )
        assert _load_persisted_patterns_from_sqlite(db, "default") == []


# =============================================================================
# Category → recommendation routing
# =============================================================================


class TestPatternsToRecommendations:
    def test_routes_preference_to_memory_file(self):
        from headroom.learn.models import RecommendationTarget

        patterns = [
            ExtractedPattern(
                category=PatternCategory.PREFERENCE,
                content="User prefers terse output",
                importance=0.8,
                evidence_count=3,
            ),
        ]
        recs = _patterns_to_recommendations(patterns)
        assert len(recs) == 1
        assert recs[0].target == RecommendationTarget.MEMORY_FILE
        assert "User prefers terse output" in recs[0].content
        assert "<!-- headroom:pattern-id:" in recs[0].content
        assert recs[0].preserve_prior_items is True

    def test_routes_environment_to_context_file(self):
        from headroom.learn.models import RecommendationTarget

        patterns = [
            ExtractedPattern(
                category=PatternCategory.ENVIRONMENT,
                content="Use uv run python",
                importance=0.7,
                evidence_count=4,
            ),
        ]
        recs = _patterns_to_recommendations(patterns)
        assert len(recs) == 1
        assert recs[0].target == RecommendationTarget.CONTEXT_FILE

    def test_groups_by_category(self):
        patterns = [
            ExtractedPattern(
                category=PatternCategory.ERROR_RECOVERY,
                content="A",
                importance=0.5,
                evidence_count=2,
            ),
            ExtractedPattern(
                category=PatternCategory.ERROR_RECOVERY,
                content="B",
                importance=0.5,
                evidence_count=5,
            ),
        ]
        recs = _patterns_to_recommendations(patterns)
        assert len(recs) == 1
        # B has higher evidence, should sort first
        lines = recs[0].content.splitlines()
        assert lines[0] == "- B"
        assert lines[1] == "- A"
        assert recs[0].evidence_count == 7
        assert recs[0].preserve_prior_items is False

    def test_active_item_ids_span_every_live_pattern(self):
        """The lifecycle signal covers the whole live set, not just rendered bullets."""
        preference = ExtractedPattern(
            category=PatternCategory.PREFERENCE,
            content="User prefers terse output",
            importance=0.8,
            evidence_count=3,
        )
        environment = ExtractedPattern(
            category=PatternCategory.ENVIRONMENT,
            content="Use uv run python",
            importance=0.7,
            evidence_count=4,
        )

        recs = _patterns_to_recommendations([preference, environment])

        assert len(recs) == 2
        expected = frozenset({preference.content_hash, environment.content_hash})
        for rec in recs:
            # Each section renders one bullet but claims both ids as active, so
            # a prior item this batch left out is not read as expired.
            assert len(rec.content.splitlines()) == 1
            assert rec.active_item_ids == expected

    def test_error_recovery_carries_no_active_item_ids(self):
        """error_recovery replaces its section, so it exposes no preservation signal."""
        recs = _patterns_to_recommendations(
            [
                ExtractedPattern(
                    category=PatternCategory.ERROR_RECOVERY,
                    content="A",
                    importance=0.5,
                    evidence_count=2,
                ),
            ]
        )

        assert len(recs) == 1
        assert recs[0].active_item_ids is None

    def test_pattern_dropped_from_live_set_is_removed_from_the_file(self, tmp_path):
        """End-to-end removal invariant: an expired pattern leaves the memory file."""
        from headroom.learn.writer import _merge_into_file

        keep = ExtractedPattern(
            category=PatternCategory.PREFERENCE,
            content="User prefers terse output",
            importance=0.8,
            evidence_count=3,
        )
        expired = ExtractedPattern(
            category=PatternCategory.PREFERENCE,
            content="User prefers the legacy migration script",
            importance=0.8,
            evidence_count=3,
        )
        memory_file = tmp_path / "MEMORY.md"
        memory_file.write_text(
            _merge_into_file(memory_file, _patterns_to_recommendations([keep, expired])),
            encoding="utf-8",
        )
        assert "User prefers the legacy migration script" in memory_file.read_text()

        # Next render: the learner no longer holds the expired pattern.
        final = _merge_into_file(memory_file, _patterns_to_recommendations([keep]))

        assert "User prefers terse output" in final
        assert "User prefers the legacy migration script" not in final


# =============================================================================
# Debounced flush worker
# =============================================================================


class TestFlushDebounce:
    @pytest.mark.asyncio
    async def test_flush_worker_rate_limits(self, monkeypatch):
        """Rapid dirty flags should not cause rapid flush_to_file calls."""
        from headroom.memory import traffic_learner as tl_mod

        # Shorten debounce for a fast test
        monkeypatch.setattr(tl_mod, "FLUSH_DEBOUNCE_SECONDS", 0.5)

        learner = TrafficLearner(backend=None, min_evidence=1)
        call_count = 0

        async def fake_flush() -> None:
            nonlocal call_count
            call_count += 1

        learner.flush_to_file = fake_flush  # type: ignore[method-assign]

        await learner.start()
        # Toggle dirty rapidly over ~1.2s, which permits at most ~2 flushes.
        for _ in range(30):
            learner._flush_dirty = True
            await __import__("asyncio").sleep(0.04)

        await learner.stop()

        # start() kicked a flush dirty→false at some point; stop() also calls
        # flush_to_file once (final flush). We want evidence the worker did
        # NOT call flush on every sleep tick — cap is generous.
        assert call_count <= 5, f"Expected few flushes, got {call_count}"
        assert call_count >= 1, "Expected at least one flush during the burst"


# =============================================================================
# Evidence-count persistence & re-sighting bumps
# =============================================================================


class _FakeBackend:
    """Minimal LocalBackend stand-in that persists to a real SQLite file.

    Provides just enough surface area for TrafficLearner: `_config.db_path`
    (read by `_resolve_backend_db_path`) and an `async save_memory` that
    inserts a row and returns an object with `.id`.
    """

    def __init__(self, db_path):
        import types as _types

        self._config = _types.SimpleNamespace(db_path=str(db_path))
        self._db_path = str(db_path)
        self.refreshed_ids = []

    async def refresh_memory_indexes(self, memory_id: str):
        self.refreshed_ids.append(memory_id)

    async def save_memory(
        self,
        *,
        content: str,
        user_id: str,
        importance: float,
        metadata: dict,
    ):
        import json as _json
        import sqlite3 as _sql
        import types as _types
        import uuid

        mid = str(uuid.uuid4())
        conn = _sql.connect(self._db_path)
        try:
            conn.execute(
                "INSERT INTO memories (id, content, user_id, metadata, entity_refs, importance) "
                "VALUES (?,?,?,?,?,?)",
                (mid, content, user_id, _json.dumps(metadata), "[]", importance),
            )
            conn.commit()
        finally:
            conn.close()
        return _types.SimpleNamespace(id=mid)


def _init_db(path):
    import sqlite3 as _sql

    conn = _sql.connect(path)
    conn.execute(
        "CREATE TABLE memories ("
        "id TEXT PRIMARY KEY, content TEXT NOT NULL, "
        "user_id TEXT NOT NULL DEFAULT 'default', "
        "metadata TEXT NOT NULL DEFAULT '{}', "
        "entity_refs TEXT NOT NULL DEFAULT '[]', "
        "importance REAL NOT NULL DEFAULT 0.5, "
        "created_at TEXT)"
    )
    conn.commit()
    conn.close()


def _read_traffic_rows(db_path):
    import json as _json
    import sqlite3 as _sql

    conn = _sql.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, content, metadata FROM memories "
            "WHERE json_extract(metadata, '$.source') = 'traffic_learner'"
        ).fetchall()
    finally:
        conn.close()
    return [(r[0], r[1], _json.loads(r[2])) for r in rows]


async def _wait_for_saved(learner: TrafficLearner, count: int, db_path) -> None:
    """Wait until at least `count` traffic_learner rows exist in the DB."""
    import asyncio as _asyncio

    for _ in range(100):
        if len(_read_traffic_rows(db_path)) >= count:
            return
        await _asyncio.sleep(0.02)
    raise AssertionError(
        f"Timeout waiting for {count} saved row(s); got {len(_read_traffic_rows(db_path))}"
    )


async def _wait_for_evidence(db_path, content, count):
    for _ in range(100):
        found = [
            meta["evidence_count"]
            for _, text, meta in _read_traffic_rows(db_path)
            if text == content
        ]
        if found == [count]:
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"Expected one row with evidence {count}; got {found}")


class _ObservedBackend(_FakeBackend):
    def __init__(self, db_path):
        super().__init__(db_path)
        self.entered = asyncio.Event()
        self.attempted = asyncio.Event()
        self.release = None
        self.committed = asyncio.Event()
        self.after_commit_release = None
        self.fail_after_commit = False

    async def save_memory(self, **kwargs):
        self.entered.set()
        try:
            if self.release is not None:
                await self.release.wait()
            memory = await super().save_memory(**kwargs)
            self.committed.set()
            if self.after_commit_release is not None:
                await self.after_commit_release.wait()
            if self.fail_after_commit:
                raise RuntimeError("indexing failed after commit")
            return memory
        finally:
            self.attempted.set()


class TestSaveRecovery:
    @staticmethod
    async def _feed(learner, content, count):
        for _ in range(count):
            await learner._accumulate(
                ExtractedPattern(
                    category=PatternCategory.PREFERENCE,
                    content=content,
                    importance=0.7,
                )
            )

    @pytest.mark.asyncio
    async def test_failed_save_retries_with_accumulated_evidence(self, tmp_path):
        import sqlite3

        db = tmp_path / "memory.db"
        _init_db(db)
        with sqlite3.connect(db) as conn:
            conn.execute(
                "CREATE TRIGGER reject_save BEFORE INSERT ON memories "
                "BEGIN SELECT RAISE(ABORT, 'backend unavailable'); END"
            )
        backend = _ObservedBackend(db)
        backend.release = asyncio.Event()
        learner = TrafficLearner(backend=backend, min_evidence=3)
        await learner.start()
        try:
            await self._feed(learner, "Use uv for Python packages.", 3)
            await asyncio.wait_for(backend.entered.wait(), 2)
            await self._feed(learner, "Use uv for Python packages.", 2)
            backend.release.set()
            await asyncio.wait_for(backend.attempted.wait(), 2)
            assert _read_traffic_rows(db) == []
            with sqlite3.connect(db) as conn:
                conn.execute("DROP TRIGGER reject_save")
            await self._feed(learner, "Use uv for Python packages.", 1)
            await _wait_for_saved(learner, 1, db)
        finally:
            await learner.stop()
        rows = _read_traffic_rows(db)
        assert len(rows) == 1
        assert rows[0][1] == "Use uv for Python packages."
        assert rows[0][2]["evidence_count"] == 6

    @pytest.mark.asyncio
    @pytest.mark.parametrize("in_flight", [False, True])
    async def test_queued_and_inflight_observations_reach_the_saved_row(self, tmp_path, in_flight):
        db = tmp_path / "memory.db"
        _init_db(db)
        backend = _ObservedBackend(db)
        backend.release = asyncio.Event()
        learner = TrafficLearner(backend=backend, min_evidence=3)
        content = "Use uv for Python packages."
        try:
            if in_flight:
                await learner.start()
                await self._feed(learner, content, 3)
                await asyncio.wait_for(backend.entered.wait(), 2)
                await self._feed(learner, content, 2)
                backend.release.set()
            else:
                await self._feed(learner, content, 5)
                backend.release.set()
                await learner.start()
            await _wait_for_evidence(db, content, 5)
        finally:
            backend.release.set()
            await learner.stop()
        rows = _read_traffic_rows(db)
        assert len(rows) == 1
        assert rows[0][2]["evidence_count"] == 5
        assert _parse_iso_timestamp(rows[0][2]["last_seen_at"]) >= _parse_iso_timestamp(
            rows[0][2]["first_seen_at"]
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("cancelled", [False, True])
    async def test_postcommit_failure_or_cancellation_reuses_the_committed_row(
        self, tmp_path, cancelled
    ):
        db = tmp_path / "memory.db"
        _init_db(db)
        backend = _ObservedBackend(db)
        backend.after_commit_release = asyncio.Event()
        backend.fail_after_commit = not cancelled
        learner = TrafficLearner(backend=backend, min_evidence=3)
        content = "Use uv for Python packages."
        await learner.start()
        try:
            await self._feed(learner, content, 3)
            await asyncio.wait_for(backend.committed.wait(), 2)
            committed = _read_traffic_rows(db)
            assert len(committed) == 1
            assert committed[0][2]["evidence_count"] == 3
            await self._feed(learner, content, 2)
            if cancelled:
                await learner.stop()
                learner = TrafficLearner(backend=backend, min_evidence=3)
                await learner.start()
            else:
                backend.after_commit_release.set()
                await asyncio.wait_for(backend.attempted.wait(), 2)
            backend.fail_after_commit = False
            backend.after_commit_release.set()
            await self._feed(learner, content, 1)
            await _wait_for_evidence(db, content, 6)
        finally:
            backend.after_commit_release.set()
            await learner.stop()
        rows = _read_traffic_rows(db)
        assert len(rows) == 1
        assert rows[0][0] == committed[0][0]
        assert rows[0][2]["evidence_count"] == 6

    @pytest.mark.asyncio
    async def test_repeated_index_repair_failures_remain_pending(self, tmp_path):
        db = tmp_path / "memory.db"
        _init_db(db)
        backend = _ObservedBackend(db)
        backend.fail_after_commit = True
        refresh = backend.refresh_memory_indexes
        refresh_attempted = asyncio.Event()
        failures_left = 2

        async def failing_refresh(memory_id):
            nonlocal failures_left
            try:
                if failures_left:
                    failures_left -= 1
                    raise RuntimeError("index unavailable")
                await refresh(memory_id)
            finally:
                refresh_attempted.set()

        backend.refresh_memory_indexes = failing_refresh
        learner = TrafficLearner(backend=backend, min_evidence=3)
        content = "Use uv for Python packages."
        await learner.start()
        try:
            await self._feed(learner, content, 3)
            await asyncio.wait_for(backend.attempted.wait(), 2)
            committed = _read_traffic_rows(db)
            assert len(committed) == 1
            memory_id, _, metadata = committed[0]
            h = metadata["content_hash"]
            save_token = metadata["learner_save_token"]
            assert h not in learner._saved_hashes
            assert learner._pattern_counts[h][1] == 3
            assert learner._save_tokens[h] == save_token

            for extra, expected in ((2, 5), (1, 6)):
                refresh_attempted.clear()
                await self._feed(learner, content, extra)
                await asyncio.wait_for(refresh_attempted.wait(), 2)
                rows = _read_traffic_rows(db)
                assert len(rows) == 1
                assert rows[0][0] == memory_id
                assert rows[0][2]["evidence_count"] == expected
                assert rows[0][2]["learner_saved_evidence"] == expected
                assert h not in learner._saved_hashes
                assert learner._pattern_counts[h][1] == expected
                assert learner._save_tokens[h] == save_token

            refresh_attempted.clear()
            await self._feed(learner, content, 1)
            await asyncio.wait_for(refresh_attempted.wait(), 2)
            rows = _read_traffic_rows(db)
            assert len(rows) == 1
            assert rows[0][0] == memory_id
            assert rows[0][2]["evidence_count"] == 7
            assert rows[0][2]["learner_saved_evidence"] == 7
            assert h in learner._saved_hashes
            assert h not in learner._pattern_counts
            assert h not in learner._save_tokens
        finally:
            await learner.stop()

    @pytest.mark.asyncio
    async def test_shutdown_keeps_failed_evidence_and_drains_other_queued_saves(self, tmp_path):
        import sqlite3

        db = tmp_path / "memory.db"
        _init_db(db)
        failed = "Use uv for Python packages."
        saved = "Keep pull request descriptions short."
        with sqlite3.connect(db) as conn:
            conn.execute(
                "CREATE TRIGGER reject_one_save BEFORE INSERT ON memories "
                "WHEN NEW.content = 'Use uv for Python packages.' "
                "BEGIN SELECT RAISE(ABORT, 'backend unavailable'); END"
            )
        backend = _FakeBackend(db)
        learner = TrafficLearner(backend=backend, min_evidence=3)
        await self._feed(learner, failed, 3)
        await self._feed(learner, saved, 3)
        await learner.stop()
        assert {content: meta["evidence_count"] for _, content, meta in _read_traffic_rows(db)} == {
            saved: 3
        }

        with sqlite3.connect(db) as conn:
            conn.execute("DROP TRIGGER reject_one_save")
        restored = TrafficLearner(backend=backend, min_evidence=3)
        await restored.start()
        try:
            await self._feed(restored, failed, 1)
            await _wait_for_evidence(db, failed, 4)
        finally:
            await restored.stop()
        assert {content: meta["evidence_count"] for _, content, meta in _read_traffic_rows(db)} == {
            failed: 4,
            saved: 3,
        }

    @pytest.mark.asyncio
    async def test_reconciliation_retries_a_failed_sql_update_without_losing_evidence(
        self, tmp_path
    ):
        import sqlite3

        db = tmp_path / "memory.db"
        _init_db(db)
        backend = _ObservedBackend(db)
        backend.fail_after_commit = True
        learner = TrafficLearner(backend=backend, min_evidence=3)
        reconciled = asyncio.Event()
        bump = learner._bump_persisted_evidence

        async def observed_bump(*args, **kwargs):
            try:
                return await bump(*args, **kwargs)
            finally:
                reconciled.set()

        learner._bump_persisted_evidence = observed_bump
        content = "Use uv for Python packages."
        await learner.start()
        try:
            await self._feed(learner, content, 3)
            await asyncio.wait_for(backend.attempted.wait(), 2)
            committed = _read_traffic_rows(db)
            assert len(committed) == 1
            memory_id, _, metadata = committed[0]
            h = metadata["content_hash"]
            token = metadata["learner_save_token"]
            with sqlite3.connect(db) as conn:
                conn.execute(
                    "CREATE TRIGGER reject_update BEFORE UPDATE ON memories "
                    "BEGIN SELECT RAISE(ABORT, 'backend unavailable'); END"
                )
            await self._feed(learner, content, 2)
            await asyncio.wait_for(reconciled.wait(), 2)
            rows = _read_traffic_rows(db)
            assert len(rows) == 1
            assert rows[0][0] == memory_id
            assert rows[0][2]["evidence_count"] == 3
            assert rows[0][2]["learner_saved_evidence"] == 3
            assert learner._pattern_counts[h][1] == 5
            assert learner._save_tokens[h] == token
            assert h not in learner._saved_hashes

            with sqlite3.connect(db) as conn:
                conn.execute("DROP TRIGGER reject_update")
            reconciled.clear()
            await self._feed(learner, content, 1)
            await asyncio.wait_for(reconciled.wait(), 2)
            rows = _read_traffic_rows(db)
            assert len(rows) == 1
            assert rows[0][0] == memory_id
            assert rows[0][2]["evidence_count"] == 6
            assert rows[0][2]["learner_saved_evidence"] == 6
            assert h in learner._saved_hashes
            assert h not in learner._pattern_counts
            assert h not in learner._save_tokens
        finally:
            await learner.stop()

    @pytest.mark.asyncio
    async def test_confirmed_evidence_survives_best_effort_index_refresh_failure(self, tmp_path):
        db = tmp_path / "memory.db"
        _init_db(db)
        backend = _FakeBackend(db)
        learner = TrafficLearner(backend=backend, min_evidence=3)
        content = "Use uv for Python packages."
        await learner.start()
        try:
            await self._feed(learner, content, 3)
            await _wait_for_saved(learner, 1, db)
            committed = _read_traffic_rows(db)
            assert len(committed) == 1
            memory_id, _, metadata = committed[0]
            h = metadata["content_hash"]

            async def failing_refresh(memory_id):
                raise RuntimeError("index unavailable")

            backend.refresh_memory_indexes = failing_refresh
            await self._feed(learner, content, 2)
            rows = _read_traffic_rows(db)
            assert len(rows) == 1
            assert rows[0][0] == memory_id
            assert rows[0][2]["evidence_count"] == 5
            assert h in learner._saved_hashes
            assert h not in learner._pattern_counts
            assert h not in learner._save_tokens
        finally:
            await learner.stop()

    @pytest.mark.asyncio
    async def test_late_reconciliation_preserves_other_and_already_counted_sightings(
        self, tmp_path
    ):
        db = tmp_path / "memory.db"
        _init_db(db)
        backend = _FakeBackend(db)
        memory = await backend.save_memory(
            content="Use uv for Python packages.",
            user_id="default",
            importance=0.7,
            metadata={
                "source": "traffic_learner",
                "evidence_count": 3,
                "learner_save_token": "save-attempt",
                "learner_saved_evidence": 3,
            },
        )
        learner = TrafficLearner(backend=backend, min_evidence=3)
        await learner._bump_persisted_evidence(
            memory.id, last_seen_at="2024-01-02T00:00:00+00:00", save_attempt=("save-attempt", 5)
        )
        await learner._bump_persisted_evidence(memory.id, last_seen_at="2024-01-04T00:00:00+00:00")
        await learner._bump_persisted_evidence(
            memory.id, last_seen_at="2024-01-03T00:00:00+00:00", save_attempt=("save-attempt", 6)
        )
        await learner._bump_persisted_evidence(
            memory.id, last_seen_at="2024-01-02T00:00:00+00:00", save_attempt=("save-attempt", 5)
        )
        rows = _read_traffic_rows(db)
        assert len(rows) == 1
        assert rows[0][2]["evidence_count"] == 7
        assert rows[0][2]["learner_saved_evidence"] == 6
        assert rows[0][2]["last_seen_at"] == "2024-01-04T00:00:00+00:00"

    @pytest.mark.asyncio
    async def test_full_queue_preserves_evidence_for_a_later_sighting(self, tmp_path):
        db = tmp_path / "memory.db"
        _init_db(db)
        learner = TrafficLearner(backend=_FakeBackend(db), min_evidence=3)
        learner._save_queue = asyncio.Queue(maxsize=1)
        await self._feed(learner, "Use uv for Python packages.", 3)
        await self._feed(learner, "Keep pull request descriptions short.", 3)
        await learner.start()
        try:
            await _wait_for_saved(learner, 1, db)
            await self._feed(learner, "Keep pull request descriptions short.", 1)
            await _wait_for_saved(learner, 2, db)
        finally:
            await learner.stop()
        assert {content: meta["evidence_count"] for _, content, meta in _read_traffic_rows(db)} == {
            "Use uv for Python packages.": 3,
            "Keep pull request descriptions short.": 4,
        }

    @pytest.mark.asyncio
    async def test_cancelled_save_survives_restart(self, tmp_path):
        db = tmp_path / "memory.db"
        _init_db(db)
        backend = _ObservedBackend(db)
        backend.release = asyncio.Event()
        learner = TrafficLearner(backend=backend, min_evidence=3)
        await learner.start()
        await self._feed(learner, "Use uv for Python packages.", 3)
        await asyncio.wait_for(backend.entered.wait(), 2)
        await self._feed(learner, "Use uv for Python packages.", 2)
        await learner.stop()
        restarted = TrafficLearner(backend=_FakeBackend(db), min_evidence=3)
        await restarted.start()
        try:
            await self._feed(restarted, "Use uv for Python packages.", 1)
            await _wait_for_saved(restarted, 1, db)
        finally:
            await restarted.stop()
        rows = _read_traffic_rows(db)
        assert len(rows) == 1
        assert rows[0][2]["evidence_count"] == 6


class TestUserScopedPersistence:
    """Learners sharing one memory.db only read their own user's rows."""

    @pytest.mark.asyncio
    async def test_hydration_ignores_other_users_rows(self, tmp_path, monkeypatch):
        import json
        import sqlite3

        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        (tmp_path / "home").mkdir()
        db = tmp_path / "memory.db"
        _init_db(db)
        backend = _FakeBackend(db)
        content = "Use uv for Python packages."
        await backend.save_memory(
            content=content,
            user_id="alice",
            importance=0.7,
            metadata={
                "source": "traffic_learner",
                "category": "preference",
                "evidence_count": 3,
                "last_seen_at": "2026-02-01T00:00:00+00:00",
            },
        )
        learner = TrafficLearner(backend=backend, user_id="bob", min_evidence=3, dedup_window=1)
        await learner.start()
        try:
            for _ in range(3):
                await learner._accumulate(
                    ExtractedPattern(
                        category=PatternCategory.PREFERENCE, content=content, importance=0.7
                    )
                )
            await _wait_for_saved(learner, 2, db)
        finally:
            await learner.stop()

        with sqlite3.connect(db) as conn:
            rows = conn.execute("SELECT user_id, metadata FROM memories").fetchall()
        evidence = {user_id: json.loads(meta)["evidence_count"] for user_id, meta in rows}
        assert evidence == {"alice": 3, "bob": 3}

    @pytest.mark.asyncio
    async def test_collected_patterns_exclude_other_users(self, tmp_path):
        db = tmp_path / "memory.db"
        _init_db(db)
        backend = _FakeBackend(db)
        for user_id, content in (
            ("alice", "Alice-only deployment procedure."),
            ("bob", "Bob's package workflow."),
        ):
            await backend.save_memory(
                content=content,
                user_id=user_id,
                importance=0.7,
                metadata={
                    "source": "traffic_learner",
                    "category": "preference",
                    "evidence_count": 5,
                },
            )

        learner = TrafficLearner(backend=backend, user_id="bob")
        contents = [p.content for p in learner._collect_all_patterns()]
        assert contents == ["Bob's package workflow."]


class TestEvidencePersistence:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("min_evidence", [1, 2, 5])
    async def test_persists_at_configured_evidence_threshold(self, tmp_path, min_evidence):
        db = tmp_path / "memory.db"
        _init_db(db)
        learner = TrafficLearner(backend=_FakeBackend(db), min_evidence=min_evidence)
        await learner.start()
        try:
            for _ in range(min_evidence - 1):
                await learner._accumulate(
                    ExtractedPattern(
                        category=PatternCategory.PREFERENCE,
                        content="Use uv for Python packages.",
                        importance=0.7,
                    )
                )
            assert _read_traffic_rows(db) == []
            await learner._accumulate(
                ExtractedPattern(
                    category=PatternCategory.PREFERENCE,
                    content="Use uv for Python packages.",
                    importance=0.7,
                )
            )
            await _wait_for_saved(learner, 1, db)
        finally:
            await learner.stop()
        rows = _read_traffic_rows(db)
        assert len(rows) == 1
        assert rows[0][1] == "Use uv for Python packages."
        assert rows[0][2]["evidence_count"] == min_evidence

    @pytest.mark.asyncio
    async def test_save_persists_actual_evidence_count(self, tmp_path):
        """The count written to the DB reflects total sightings, not the default 1."""
        db = tmp_path / "memory.db"
        _init_db(db)
        backend = _FakeBackend(db)
        learner = TrafficLearner(backend=backend, min_evidence=3)
        await learner.start()

        pattern_kwargs = {
            "category": PatternCategory.ENVIRONMENT,
            "content": "Use /usr/bin/python3 for system scripts.",
            "importance": 0.6,
        }
        for _ in range(3):
            await learner._accumulate(ExtractedPattern(**pattern_kwargs))
        await _wait_for_saved(learner, 1, db)
        await learner.stop()

        rows = _read_traffic_rows(db)
        assert len(rows) == 1
        assert rows[0][2]["evidence_count"] == 3

    @pytest.mark.asyncio
    async def test_resighting_bumps_persisted_row(self, tmp_path):
        """Sightings after save bump the existing row instead of creating duplicates."""
        db = tmp_path / "memory.db"
        _init_db(db)
        backend = _FakeBackend(db)
        learner = TrafficLearner(backend=backend, min_evidence=2)
        await learner.start()

        def mk() -> ExtractedPattern:
            return ExtractedPattern(
                category=PatternCategory.PREFERENCE,
                content="User preference: terse replies.",
                importance=0.7,
            )

        # Two sightings → save with evidence_count=2.
        await learner._accumulate(mk())
        await learner._accumulate(mk())
        await _wait_for_saved(learner, 1, db)

        # Three more sightings → three bumps.
        for _ in range(3):
            await learner._accumulate(mk())
        await learner.stop()

        rows = _read_traffic_rows(db)
        assert len(rows) == 1, "re-sightings must not create duplicate rows"
        assert rows[0][2]["evidence_count"] == 5

    @pytest.mark.asyncio
    async def test_hydrate_prevents_cross_session_duplicates(self, tmp_path):
        """A second session re-sighting an already-persisted pattern bumps, doesn't insert."""
        import json as _json
        import sqlite3 as _sql

        db = tmp_path / "memory.db"
        _init_db(db)

        # Session 1 row pre-seeded directly.
        seeded_content = "Command `foo` fails; use `bar` instead."
        conn = _sql.connect(db)
        conn.execute(
            "INSERT INTO memories (id, content, metadata, entity_refs, importance) "
            "VALUES (?,?,?,?,?)",
            (
                "seed-id",
                seeded_content,
                _json.dumps(
                    {
                        "source": "traffic_learner",
                        "category": "error_recovery",
                        "evidence_count": 2,
                    }
                ),
                "[]",
                0.7,
            ),
        )
        conn.commit()
        conn.close()

        # Session 2: fresh learner, hydrates from DB on start().
        backend = _FakeBackend(db)
        learner = TrafficLearner(backend=backend, min_evidence=2)
        await learner.start()

        def mk() -> ExtractedPattern:
            return ExtractedPattern(
                category=PatternCategory.ERROR_RECOVERY,
                content=seeded_content,
                importance=0.7,
            )

        # Two sightings: both should bump the seeded row (no duplicates).
        await learner._accumulate(mk())
        await learner._accumulate(mk())
        await learner.stop()

        rows = _read_traffic_rows(db)
        assert len(rows) == 1
        assert rows[0][0] == "seed-id"
        assert rows[0][2]["evidence_count"] == 4


# =============================================================================
# flush_to_file end-to-end + early-return paths
# =============================================================================


class _FakeWriteResult:
    def __init__(self, files_written):
        self.files_written = files_written


class _FakeWriter:
    def __init__(self):
        self.calls: list[tuple] = []
        self.files_to_return: list = []
        self.raise_on_write = False

    def write(self, recommendations, project, *, dry_run):
        self.calls.append((list(recommendations), project, dry_run))
        if self.raise_on_write:
            raise RuntimeError("boom")
        return _FakeWriteResult(list(self.files_to_return))


class _FakePlugin:
    def __init__(self, roots, writer, discover_raises=False):
        self._roots = roots
        self._writer = writer
        self._discover_raises = discover_raises

    def discover_projects(self):
        if self._discover_raises:
            raise RuntimeError("discover blew up")
        return list(self._roots)

    def create_writer(self):
        return self._writer


def _install_plugin_registry(monkeypatch, plugin):
    """Stub out headroom.learn.registry so flush_to_file uses our fake."""
    import sys
    import types as _types

    fake = _types.ModuleType("headroom.learn.registry")
    fake.auto_detect_plugins = lambda: [plugin] if plugin is not None else []  # type: ignore[attr-defined]
    fake.get_plugin = lambda agent_type: plugin  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "headroom.learn.registry", fake)
    import headroom.learn as learn_pkg

    monkeypatch.setattr(learn_pkg, "registry", fake, raising=False)


def _make_project(path):
    from pathlib import Path as _P

    from headroom.learn.models import ProjectInfo

    p = _P(path)
    return ProjectInfo(name=p.name, project_path=p, data_path=p)


class TestFlushToFile:
    @pytest.mark.asyncio
    async def test_end_to_end_writes_per_project(self, tmp_path, monkeypatch):
        """Happy path: anchored patterns → bucketed per project → writer called."""
        db = tmp_path / "memory.db"
        _init_db(db)
        backend = _FakeBackend(db)
        project_path = tmp_path.resolve()

        learner = TrafficLearner(backend=backend, agent_type="claude", min_evidence=2)
        writer = _FakeWriter()
        writer.files_to_return = [project_path / "CLAUDE.md"]
        proj = _make_project(str(project_path))
        plugin = _FakePlugin(roots=[proj], writer=writer)
        _install_plugin_registry(monkeypatch, plugin)

        # Need the save worker running so accumulated patterns actually land in
        # the DB where flush_to_file reads them.
        await learner.start()
        try:

            def mk() -> ExtractedPattern:
                return ExtractedPattern(
                    category=PatternCategory.ENVIRONMENT,
                    content=f"Use /usr/bin/python3 at {project_path}/main.py",
                    importance=0.6,
                )

            # Two sightings → save at evidence_count=2 (crosses live-flush gate).
            await learner._accumulate(mk())
            await learner._accumulate(mk())
            await _wait_for_saved(learner, 1, db)

            await learner.flush_to_file()
        finally:
            await learner.stop()

        assert len(writer.calls) >= 1
        recs, written_proj, dry_run = writer.calls[0]
        assert dry_run is False
        assert written_proj is proj
        assert len(recs) == 1
        assert "python3" in recs[0].content

    @pytest.mark.asyncio
    async def test_shutdown_flush_respects_min_evidence(self, tmp_path, monkeypatch):
        """Regression: stop() must not bypass the evidence gate.

        Earlier behavior collapsed min_evidence to 1 at shutdown, persisting
        every singleton pattern. This is exactly inverted: singletons are the
        *least* trustworthy patterns. The gate must use self._min_evidence at
        all times, including stop()'s final flush.
        """
        writer = _FakeWriter()
        proj = _make_project(str(tmp_path))
        plugin = _FakePlugin(roots=[proj], writer=writer)
        _install_plugin_registry(monkeypatch, plugin)

        learner = TrafficLearner(backend=None, agent_type="claude", min_evidence=5)
        # Singleton pattern: should NOT survive the shutdown flush.
        learner._pattern_counts["h"] = (
            ExtractedPattern(
                category=PatternCategory.ENVIRONMENT,
                content=f"singleton at {tmp_path}/main.py",
                importance=0.5,
                evidence_count=1,
            ),
            1,
        )
        await learner.stop()  # triggers a final flush_to_file
        assert writer.calls == [], "singleton survived the shutdown gate"

    @pytest.mark.asyncio
    async def test_early_returns_no_plugin(self, monkeypatch):
        """No plugin detected → flush is a no-op."""
        learner = TrafficLearner(backend=None, agent_type="unknown", min_evidence=1)
        _install_plugin_registry(monkeypatch, None)
        # Seed an accumulator entry so the check isn't vacuously "no patterns".
        learner._pattern_counts["h"] = (
            ExtractedPattern(
                category=PatternCategory.ENVIRONMENT,
                content="x",
                importance=0.5,
                evidence_count=2,
            ),
            2,
        )
        await learner.flush_to_file()  # returns without raising

    @pytest.mark.asyncio
    async def test_early_return_no_patterns(self, monkeypatch):
        """Empty accumulator and empty DB → flush returns without calling writer."""
        writer = _FakeWriter()
        plugin = _FakePlugin(roots=[_make_project("/x/a")], writer=writer)
        _install_plugin_registry(monkeypatch, plugin)

        learner = TrafficLearner(backend=None, agent_type="claude", min_evidence=1)
        await learner.flush_to_file()
        assert writer.calls == []

    @pytest.mark.asyncio
    async def test_discover_projects_failure_is_swallowed(self, monkeypatch):
        """If plugin.discover_projects raises, flush logs and returns."""
        writer = _FakeWriter()
        plugin = _FakePlugin(roots=[], writer=writer, discover_raises=True)
        _install_plugin_registry(monkeypatch, plugin)

        learner = TrafficLearner(backend=None, agent_type="claude", min_evidence=1)
        learner._pattern_counts["h"] = (
            ExtractedPattern(
                category=PatternCategory.ENVIRONMENT,
                content="whatever",
                importance=0.5,
                evidence_count=2,
            ),
            2,
        )
        await learner.flush_to_file()
        assert writer.calls == []  # no roots → short-circuits before writer

    @pytest.mark.asyncio
    async def test_discover_projects_does_not_block_the_event_loop(self, tmp_path, monkeypatch):
        """A slow discover_projects must not stall other loop work.

        discover_projects walks the filesystem; on a large home tree it takes
        minutes. Called inline it froze the loop, so uvicorn stopped answering
        /readyz and supervisors killed a proxy that was only busy.
        """
        writer = _FakeWriter()
        project_path = tmp_path.resolve()
        plugin = _FakePlugin(roots=[_make_project(str(project_path))], writer=writer)

        release = threading.Event()

        def slow_discover():
            release.wait(timeout=5)
            return [_make_project(str(project_path))]

        plugin.discover_projects = slow_discover  # type: ignore[method-assign]
        _install_plugin_registry(monkeypatch, plugin)

        learner = TrafficLearner(backend=None, agent_type="claude", min_evidence=1)
        learner._pattern_counts["h"] = (
            ExtractedPattern(
                category=PatternCategory.ENVIRONMENT,
                content=f"Working test command: cd {project_path} && pytest",
                importance=0.5,
                evidence_count=2,
            ),
            2,
        )

        flush = asyncio.create_task(learner.flush_to_file())
        # The loop stays responsive while discover_projects is stuck.
        await asyncio.wait_for(asyncio.sleep(0), timeout=1)
        assert not flush.done()
        release.set()
        await asyncio.wait_for(flush, timeout=5)
        assert writer.calls, "flush should still complete once discovery returns"

    @pytest.mark.asyncio
    async def test_unanchored_patterns_dropped(self, tmp_path, monkeypatch):
        """Patterns with no path anchoring are dropped before writer is called."""
        writer = _FakeWriter()
        project_path = tmp_path.resolve()
        plugin = _FakePlugin(roots=[_make_project(str(project_path))], writer=writer)
        _install_plugin_registry(monkeypatch, plugin)

        learner = TrafficLearner(backend=None, agent_type="claude", min_evidence=1)
        # Content has no absolute path — should be dropped as un-anchored.
        learner._pattern_counts["h"] = (
            ExtractedPattern(
                category=PatternCategory.PREFERENCE,
                content="User preference: use terse output",
                importance=0.7,
                evidence_count=2,
            ),
            2,
        )
        await learner.flush_to_file()
        assert writer.calls == []

    @pytest.mark.asyncio
    async def test_writer_exception_does_not_propagate(self, tmp_path, monkeypatch):
        """A writer raising should be logged; flush must not bubble the error."""
        writer = _FakeWriter()
        writer.raise_on_write = True
        project_path = tmp_path.resolve()
        plugin = _FakePlugin(roots=[_make_project(str(project_path))], writer=writer)
        _install_plugin_registry(monkeypatch, plugin)

        learner = TrafficLearner(backend=None, agent_type="claude", min_evidence=1)
        learner._pattern_counts["h"] = (
            ExtractedPattern(
                category=PatternCategory.ENVIRONMENT,
                content=f"Use {project_path}/tool.py",
                importance=0.6,
                evidence_count=2,
            ),
            2,
        )
        await learner.flush_to_file()  # must not raise
        assert len(writer.calls) == 1


# =============================================================================
# Internal helper edge cases — _resolve_backend_db_path / _collect_all_patterns
# / _hydrate_persisted_state / _bump_persisted_evidence
# =============================================================================


class TestBackendResolution:
    def test_resolve_none_backend(self):
        from headroom.memory.traffic_learner import _resolve_backend_db_path

        assert _resolve_backend_db_path(None) is None

    def test_resolve_backend_without_config(self):
        from headroom.memory.traffic_learner import _resolve_backend_db_path

        class _Bare:
            pass

        assert _resolve_backend_db_path(_Bare()) is None

    def test_resolve_backend_with_empty_db_path(self):
        import types as _types

        from headroom.memory.traffic_learner import _resolve_backend_db_path

        backend = _types.SimpleNamespace(_config=_types.SimpleNamespace(db_path=""))
        assert _resolve_backend_db_path(backend) is None


class TestCollectAllPatterns:
    @pytest.mark.asyncio
    async def test_merges_db_and_accumulator(self, tmp_path):
        """Patterns in both DB and accumulator get evidence_count summed by hash."""
        db = tmp_path / "memory.db"
        _init_db(db)
        backend = _FakeBackend(db)

        # Seed DB with a traffic_learner row at evidence_count=3.
        await backend.save_memory(
            content="shared pattern",
            user_id="t",
            importance=0.5,
            metadata={
                "source": "traffic_learner",
                "category": "environment",
                "evidence_count": 3,
            },
        )

        learner = TrafficLearner(backend=backend, user_id="t", min_evidence=1)
        # Same content in accumulator with count=2; hash matches.
        p = ExtractedPattern(
            category=PatternCategory.ENVIRONMENT,
            content="shared pattern",
            importance=0.5,
        )
        learner._pattern_counts[p.content_hash] = (p, 2)

        merged = learner._collect_all_patterns()
        assert len(merged) == 1
        assert merged[0].evidence_count == 3 + 2

    def test_handles_missing_db_gracefully(self, tmp_path):
        """A backend pointing to a nonexistent DB is skipped, not raised."""
        backend = _FakeBackend(tmp_path / "absent.db")  # file not created
        learner = TrafficLearner(backend=backend, min_evidence=1)
        merged = learner._collect_all_patterns()
        assert merged == []


class TestHydrateEdgeCases:
    @pytest.mark.asyncio
    async def test_no_backend(self):
        """start() with backend=None hydrates to empty state and still runs."""
        learner = TrafficLearner(backend=None, min_evidence=1)
        await learner.start()
        try:
            assert learner._saved_hashes == set()
            assert learner._persisted_ids == {}
        finally:
            await learner.stop()

    @pytest.mark.asyncio
    async def test_missing_db_file(self, tmp_path):
        """Backend with a db_path that doesn't exist → hydrate is a no-op."""
        backend = _FakeBackend(tmp_path / "not-there.db")
        learner = TrafficLearner(backend=backend, min_evidence=1)
        await learner._hydrate_persisted_state()
        assert learner._saved_hashes == set()
        assert learner._persisted_ids == {}

    @pytest.mark.asyncio
    async def test_unreadable_db_warns_on_hydration(self, tmp_path):
        """A memory.db that cannot be read must say so; a missing one stays quiet."""
        import logging

        records: list[logging.LogRecord] = []

        class _Collect(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        handler = _Collect(level=logging.DEBUG)
        logger = logging.getLogger("headroom.memory.traffic_learner")
        logger.addHandler(handler)
        try:
            await TrafficLearner(
                backend=_FakeBackend(tmp_path / "not-there.db"), min_evidence=1
            )._hydrate_persisted_state()
            assert [r for r in records if r.levelno >= logging.WARNING] == []

            bad = tmp_path / "memory.db"
            bad.write_bytes(b"this is not a sqlite database" * 100)
            learner = TrafficLearner(backend=_FakeBackend(bad), min_evidence=1)
            await learner._hydrate_persisted_state()
            warnings = [r for r in records if r.levelno == logging.WARNING]
            assert len(warnings) == 1
            assert "hydrate" in warnings[0].getMessage()
            assert str(bad) in warnings[0].getMessage()
            assert learner._saved_hashes == set()
        finally:
            logger.removeHandler(handler)

    @pytest.mark.asyncio
    async def test_hydration_is_bounded_to_dedup_window(self, tmp_path):
        """A persisted history larger than dedup_window must not start the
        in-memory dedup maps oversized. Hydration keeps at most dedup_window
        rows (the most-recently-seen), and both maps stay bounded with matching
        keys — otherwise a long-lived install boots with an unbounded leak that
        only trims one entry at a time."""
        import json as _json
        import sqlite3 as _sql

        db = tmp_path / "memory.db"
        _init_db(db)

        window = 5
        total = 20
        conn = _sql.connect(db)
        try:
            for i in range(total):
                conn.execute(
                    "INSERT INTO memories (id, content, metadata, entity_refs, importance) "
                    "VALUES (?,?,?,?,?)",
                    (
                        f"id-{i:02d}",
                        f"Command `cmd{i}` fails; use `alt{i}` instead.",
                        _json.dumps(
                            {
                                "source": "traffic_learner",
                                "category": "error_recovery",
                                "evidence_count": 2,
                                # Higher i == more recently seen; hydration keeps
                                # the newest `window` of these.
                                "last_seen_at": f"2026-01-01T00:{i:02d}:00+00:00",
                            }
                        ),
                        "[]",
                        0.7,
                    ),
                )
            conn.commit()
        finally:
            conn.close()

        backend = _FakeBackend(db)
        learner = TrafficLearner(backend=backend, min_evidence=2, dedup_window=window)
        await learner._hydrate_persisted_state()

        # Both maps are bounded to the window and hold exactly the same keys.
        assert len(learner._saved_hashes) <= window
        assert len(learner._persisted_ids) <= window
        assert set(learner._persisted_ids) == set(learner._saved_hashes)
        # The retained rows are the most-recently-seen ones (ids 15..19).
        assert set(learner._persisted_ids.values()) == {f"id-{i:02d}" for i in range(15, 20)}


class TestBumpEdgeCases:
    @pytest.mark.asyncio
    async def test_bump_with_no_backend_is_noop(self):
        learner = TrafficLearner(backend=None, min_evidence=1)
        # Should not raise even with no backend.
        await learner._bump_persisted_evidence("some-id")

    @pytest.mark.asyncio
    async def test_bump_with_missing_db_is_noop(self, tmp_path):
        backend = _FakeBackend(tmp_path / "absent.db")
        learner = TrafficLearner(backend=backend, min_evidence=1)
        await learner._bump_persisted_evidence("some-id")  # no exception

    @pytest.mark.asyncio
    async def test_bump_unknown_id_is_noop(self, tmp_path):
        """Updating a non-existent memory id silently affects zero rows."""
        db = tmp_path / "memory.db"
        _init_db(db)
        backend = _FakeBackend(db)
        learner = TrafficLearner(backend=backend, min_evidence=1)
        await learner._bump_persisted_evidence("no-such-id")
        assert _read_traffic_rows(db) == []
        assert backend.refreshed_ids == []


# =============================================================================
# stop() cancels the flush task
# =============================================================================


class TestStopCancels:
    @pytest.mark.asyncio
    async def test_stop_cancels_flush_task(self):
        learner = TrafficLearner(backend=None, min_evidence=1)
        await learner.start()
        assert learner._flush_task is not None and not learner._flush_task.done()
        await learner.stop()
        assert learner._flush_task is None or learner._flush_task.done()


class TestNormalizedHash:
    """Error-recovery patterns hash on recovery intent, not literal text."""

    def _mk(self, **meta) -> ExtractedPattern:
        return ExtractedPattern(
            category=PatternCategory.ERROR_RECOVERY,
            content=f"content-{meta.get('tool', 'none')}-{len(meta)}",
            importance=0.7,
            metadata=meta,
        )

    def test_read_recovery_basename_hash(self):
        a = ExtractedPattern(
            category=PatternCategory.ERROR_RECOVERY,
            content="File `/a/state.rs` does not exist. The correct path is `/a/lib.rs`.",
            importance=0.7,
            metadata={"tool": "Read", "error_path": "/a/state.rs", "success_path": "/a/lib.rs"},
        )
        b = ExtractedPattern(
            category=PatternCategory.ERROR_RECOVERY,
            content="File `/b/state.rs` does not exist. The correct path is `/b/lib.rs`.",
            importance=0.7,
            metadata={"tool": "Read", "error_path": "/b/state.rs", "success_path": "/b/lib.rs"},
        )
        assert a.content_hash == b.content_hash

    def test_bash_recovery_tail_count_collapse(self):
        a = ExtractedPattern(
            category=PatternCategory.ERROR_RECOVERY,
            content="Command `cargo check` fails. Use `cargo check --manifest-path src-tauri/Cargo.toml | tail -10` instead.",
            importance=0.7,
            metadata={
                "tool": "Bash",
                "failed_cmd": "cargo check",
                "success_cmd": "cargo check --manifest-path src-tauri/Cargo.toml | tail -10",
            },
        )
        b = ExtractedPattern(
            category=PatternCategory.ERROR_RECOVERY,
            content="Command `cargo check` fails. Use `cargo check --manifest-path src-tauri/Cargo.toml | tail -50` instead.",
            importance=0.7,
            metadata={
                "tool": "Bash",
                "failed_cmd": "cargo check",
                "success_cmd": "cargo check --manifest-path src-tauri/Cargo.toml | tail -50",
            },
        )
        assert a.content_hash == b.content_hash

    def test_bash_recovery_pipe_boundary(self):
        a = ExtractedPattern(
            category=PatternCategory.ERROR_RECOVERY,
            content="x",
            importance=0.7,
            metadata={
                "tool": "Bash",
                "failed_cmd": "grep foo bar.txt",
                "success_cmd": "grep -n foo bar.txt | head -5",
            },
        )
        b = ExtractedPattern(
            category=PatternCategory.ERROR_RECOVERY,
            content="y",
            importance=0.7,
            metadata={
                "tool": "Bash",
                "failed_cmd": "grep foo bar.txt",
                "success_cmd": "grep -n foo bar.txt | wc -l",
            },
        )
        assert a.content_hash == b.content_hash

    def test_bash_recovery_different_primary_cmd_different_hash(self):
        a = ExtractedPattern(
            category=PatternCategory.ERROR_RECOVERY,
            content="x",
            importance=0.7,
            metadata={
                "tool": "Bash",
                "failed_cmd": "cargo check",
                "success_cmd": "cargo build",
            },
        )
        b = ExtractedPattern(
            category=PatternCategory.ERROR_RECOVERY,
            content="y",
            importance=0.7,
            metadata={
                "tool": "Bash",
                "failed_cmd": "cargo check",
                "success_cmd": "cargo test",
            },
        )
        assert a.content_hash != b.content_hash

    def test_non_error_recovery_unchanged(self):
        a = ExtractedPattern(
            category=PatternCategory.ENVIRONMENT,
            content="Use /usr/bin/python3.",
            importance=0.7,
        )
        b = ExtractedPattern(
            category=PatternCategory.ENVIRONMENT,
            content="Use /opt/bin/python3.",
            importance=0.7,
        )
        assert a.content_hash != b.content_hash

    def test_error_recovery_without_tool_falls_back_to_content(self):
        """Legacy error_recovery rows without a `tool` metadata key still work."""
        a = ExtractedPattern(
            category=PatternCategory.ERROR_RECOVERY,
            content="Some legacy bullet.",
            importance=0.7,
        )
        b = ExtractedPattern(
            category=PatternCategory.ERROR_RECOVERY,
            content="Some legacy bullet.",
            importance=0.7,
        )
        assert a.content_hash == b.content_hash


class TestRefineErrorRecovery:
    """Render-time pipeline: hard floor, re-validate, collapse, rank, cap."""

    def _mk_read(
        self,
        *,
        error_path: str,
        success_path: str,
        evidence: int = 1,
        last_seen: datetime | None = None,
    ) -> ExtractedPattern:
        now = datetime.now(UTC)
        return ExtractedPattern(
            category=PatternCategory.ERROR_RECOVERY,
            content=f"File `{error_path}` does not exist. The correct path is `{success_path}`.",
            importance=0.7,
            evidence_count=evidence,
            metadata={
                "tool": "Read",
                "error_path": error_path,
                "success_path": success_path,
            },
            last_seen_at=last_seen or now,
            first_seen_at=last_seen or now,
        )

    def test_drops_patterns_beyond_hard_floor(self, tmp_path):
        target = tmp_path / "lib.rs"
        target.write_text("pub fn x() {}")
        old = self._mk_read(
            error_path=str(tmp_path / "state.rs"),
            success_path=str(target),
            last_seen=datetime.now(UTC) - timedelta(days=22),
        )
        fresh = self._mk_read(
            error_path=str(tmp_path / "other.rs"),
            success_path=str(target),
        )
        refined = _refine_error_recovery([old, fresh])
        assert fresh in refined
        assert old not in refined

    def test_revalidates_read_success_path(self, tmp_path):
        present = tmp_path / "present.rs"
        present.write_text("x")
        p_ok = self._mk_read(
            error_path=str(tmp_path / "miss.rs"),
            success_path=str(present),
        )
        p_missing = self._mk_read(
            error_path=str(tmp_path / "other.rs"),
            success_path=str(tmp_path / "gone.rs"),
        )
        refined = _refine_error_recovery([p_ok, p_missing])
        assert p_ok in refined
        assert p_missing not in refined

    def test_collapses_ambiguous_error_path(self, tmp_path):
        a = tmp_path / "a.rs"
        a.write_text("x")
        b = tmp_path / "b.rs"
        b.write_text("y")
        c = tmp_path / "c.rs"
        c.write_text("z")
        error_path = str(tmp_path / "ambiguous.rs")
        group = [
            self._mk_read(error_path=error_path, success_path=str(a), evidence=3),
            self._mk_read(error_path=error_path, success_path=str(b), evidence=2),
            self._mk_read(error_path=error_path, success_path=str(c), evidence=1),
        ]
        refined = _refine_error_recovery(group)
        assert len(refined) == 1
        collapsed = refined[0]
        assert collapsed.metadata.get("collapsed") is True
        assert collapsed.evidence_count == 6
        assert "ambiguous.rs" in collapsed.content
        assert "Glob/Grep" in collapsed.content

    def test_single_success_path_not_collapsed(self, tmp_path):
        a = tmp_path / "a.rs"
        a.write_text("x")
        error_path = str(tmp_path / "only-one-target.rs")
        patterns = [
            self._mk_read(error_path=error_path, success_path=str(a), evidence=3),
            self._mk_read(error_path=error_path, success_path=str(a), evidence=2),
        ]
        refined = _refine_error_recovery(patterns)
        # Not collapsed — only one distinct success_path.
        assert all(p.metadata.get("collapsed") is not True for p in refined)
        assert len(refined) == 2

    def test_recency_ranking_prefers_fresh_over_stale_heavy(self, tmp_path):
        target = tmp_path / "lib.rs"
        target.write_text("x")
        # Heavy but old: evidence=10, seen 10 days ago → score ~10 * 0.5**2 = 2.5
        heavy_old = self._mk_read(
            error_path=str(tmp_path / "old.rs"),
            success_path=str(target),
            evidence=10,
            last_seen=datetime.now(UTC) - timedelta(days=10),
        )
        # Light but fresh: evidence=3, seen now → score ~3
        light_fresh = self._mk_read(
            error_path=str(tmp_path / "fresh.rs"),
            success_path=str(target),
            evidence=3,
        )
        refined = _refine_error_recovery([heavy_old, light_fresh])
        assert refined[0] is light_fresh
        assert refined[1] is heavy_old

    def test_section_cap_enforced(self, tmp_path):
        target = tmp_path / "lib.rs"
        target.write_text("x")
        patterns = [
            self._mk_read(
                error_path=str(tmp_path / f"miss_{i}.rs"),
                success_path=str(target),
                evidence=i + 1,
            )
            for i in range(25)
        ]
        refined = _refine_error_recovery(patterns)
        assert len(refined) == 15
        # Highest-evidence ones kept (all are equally fresh, so evidence wins).
        kept_evidence = sorted(p.evidence_count for p in refined)
        assert kept_evidence[0] >= 11  # Bottom of top-15 out of 1..25

    def test_read_recovery_without_success_path_not_revalidated(self):
        """Read patterns lacking `success_path` in metadata skip re-validation cleanly."""
        p = ExtractedPattern(
            category=PatternCategory.ERROR_RECOVERY,
            content="Some legacy Read bullet",
            importance=0.7,
            metadata={"tool": "Read", "error_path": "/something.rs"},
            last_seen_at=datetime.now(UTC),
        )
        refined = _refine_error_recovery([p])
        assert p in refined

    def test_bash_recoveries_not_revalidated(self, tmp_path):
        """Bash patterns pass through re-validation regardless of command content."""
        bash_pat = ExtractedPattern(
            category=PatternCategory.ERROR_RECOVERY,
            content="Command `x` fails. Use `y` instead.",
            importance=0.7,
            evidence_count=1,
            metadata={
                "tool": "Bash",
                "failed_cmd": "x",
                "success_cmd": "y",
            },
            last_seen_at=datetime.now(UTC),
        )
        refined = _refine_error_recovery([bash_pat])
        assert bash_pat in refined

    def test_empty_input_returns_empty(self):
        assert _refine_error_recovery([]) == []

    def test_missing_timestamps_survive_one_render(self):
        """Patterns without timestamps are kept rather than silently dropped."""
        p = ExtractedPattern(
            category=PatternCategory.ERROR_RECOVERY,
            content="legacy bullet",
            importance=0.7,
        )
        assert p.first_seen_at is None
        assert p.last_seen_at is None
        refined = _refine_error_recovery([p])
        assert p in refined

    def test_refined_empty_skips_section_in_recommendations(self, tmp_path):
        """If all error_recovery patterns fail re-validation, no recommendation is emitted."""
        # Only pattern is a Read recovery pointing at a nonexistent success_path.
        stale = ExtractedPattern(
            category=PatternCategory.ERROR_RECOVERY,
            content="File `/a.rs` does not exist. The correct path is `/gone.rs`.",
            importance=0.7,
            metadata={
                "tool": "Read",
                "error_path": "/a.rs",
                "success_path": str(tmp_path / "does-not-exist.rs"),
            },
            last_seen_at=datetime.now(UTC),
        )
        recs = _patterns_to_recommendations([stale])
        # Section should be skipped entirely — no recommendation produced.
        assert recs == []

    def test_oserror_during_revalidation_keeps_row(self, monkeypatch):
        """Transient OS errors during path checks should not drop the row."""
        p = ExtractedPattern(
            category=PatternCategory.ERROR_RECOVERY,
            content="File `/a.rs` does not exist. The correct path is `/b.rs`.",
            importance=0.7,
            metadata={"tool": "Read", "error_path": "/a.rs", "success_path": "/b.rs"},
            last_seen_at=datetime.now(UTC),
        )

        def _raise(self):
            raise OSError("simulated permission error")

        monkeypatch.setattr("pathlib.Path.exists", _raise)
        refined = _refine_error_recovery([p])
        assert p in refined


class TestNormalizeBashForHash:
    """Bash command normalization for hash-key collapse."""

    def test_empty_string_returns_empty(self):
        assert _normalize_bash_for_hash("") == ""

    def test_no_volatile_suffix_unchanged(self):
        assert _normalize_bash_for_hash("cargo check") == "cargo check"

    def test_strips_head_suffix(self):
        assert _normalize_bash_for_hash("grep foo bar | head -20") == "grep foo bar"

    def test_strips_tail_suffix(self):
        assert _normalize_bash_for_hash("cargo check | tail -5") == "cargo check"

    def test_strips_trailing_context_flags(self):
        # The regex is anchored to end-of-string; context flags must be trailing.
        assert _normalize_bash_for_hash("grep foo bar -A 3") == "grep foo bar"

    def test_strips_stderr_redirect(self):
        assert _normalize_bash_for_hash("cargo check 2>&1") == "cargo check"

    def test_cuts_at_first_chain(self):
        # && boundary collapses to just the primary command
        assert _normalize_bash_for_hash("make build && ls") == "make build"

    def test_strips_leading_cd(self):
        # A `cd` prefix is not the primary command; keeping it collapsed every
        # cd-prefixed recovery in a project onto one hash key.
        assert _normalize_bash_for_hash("cd /tmp && ls") == "ls"
        assert _normalize_bash_for_hash('cd "C:\\a b"; cd sub && cargo check') == "cargo check"
        assert _normalize_bash_for_hash(r"cd /home/dev/my\ project && cargo check") == "cargo check"
        assert _normalize_bash_for_hash("cd /tmp") == "cd /tmp"


class TestParseIsoTimestamp:
    """Edge-case coverage for _parse_iso_timestamp."""

    def test_none_returns_none(self):
        assert _parse_iso_timestamp(None) is None

    def test_empty_string_returns_none(self):
        assert _parse_iso_timestamp("") is None

    def test_non_string_returns_none(self):
        assert _parse_iso_timestamp(12345) is None
        assert _parse_iso_timestamp(3.14) is None

    def test_invalid_format_returns_none(self):
        assert _parse_iso_timestamp("not an iso string") is None

    def test_naive_timestamp_assumed_utc(self):
        parsed = _parse_iso_timestamp("2026-04-20T12:00:00")
        assert parsed is not None
        assert parsed.tzinfo == UTC

    def test_aware_timestamp_preserved(self):
        parsed = _parse_iso_timestamp("2026-04-20T12:00:00+00:00")
        assert parsed is not None
        assert parsed.tzinfo is not None


class TestLoadPersistedPatternsTimestamps:
    """The sqlite load path reads first_seen_at / last_seen_at correctly."""

    def _make_db(self, tmp_path, rows: list[dict]):
        import json as _json
        import sqlite3 as _sql

        db = tmp_path / "memory.db"
        conn = _sql.connect(db)
        conn.execute(
            "CREATE TABLE memories ("
            "id TEXT PRIMARY KEY, content TEXT NOT NULL, "
            "user_id TEXT NOT NULL DEFAULT 'default', "
            "metadata TEXT NOT NULL DEFAULT '{}', "
            "entity_refs TEXT NOT NULL DEFAULT '[]', "
            "importance REAL NOT NULL DEFAULT 0.5, "
            "created_at TEXT)"
        )
        for i, r in enumerate(rows):
            conn.execute(
                "INSERT INTO memories "
                "(id, content, metadata, entity_refs, importance, created_at) "
                "VALUES (?,?,?,?,?,?)",
                (
                    str(i),
                    r["content"],
                    _json.dumps(r.get("metadata", {})),
                    _json.dumps(r.get("entity_refs", [])),
                    r.get("importance", 0.5),
                    r.get("created_at"),
                ),
            )
        conn.commit()
        conn.close()
        return db

    def test_reads_timestamps_from_metadata(self, tmp_path):
        db = self._make_db(
            tmp_path,
            [
                {
                    "content": "env bullet",
                    "metadata": {
                        "source": "traffic_learner",
                        "category": "environment",
                        "evidence_count": 3,
                        "first_seen_at": "2026-04-10T10:00:00+00:00",
                        "last_seen_at": "2026-04-20T15:00:00+00:00",
                    },
                }
            ],
        )
        patterns = _load_persisted_patterns_from_sqlite(db, "default")
        assert len(patterns) == 1
        p = patterns[0]
        assert p.first_seen_at is not None
        assert p.first_seen_at.year == 2026 and p.first_seen_at.month == 4
        assert p.last_seen_at is not None
        assert p.last_seen_at.day == 20

    def test_falls_back_to_created_at(self, tmp_path):
        """When metadata has no timestamps, `created_at` is used."""
        db = self._make_db(
            tmp_path,
            [
                {
                    "content": "env bullet",
                    "metadata": {
                        "source": "traffic_learner",
                        "category": "environment",
                        "evidence_count": 1,
                    },
                    "created_at": "2026-03-01T09:00:00+00:00",
                }
            ],
        )
        patterns = _load_persisted_patterns_from_sqlite(db, "default")
        assert len(patterns) == 1
        assert patterns[0].first_seen_at is not None
        assert patterns[0].first_seen_at.month == 3
        # last_seen defaults to first_seen when metadata lacks both.
        assert patterns[0].last_seen_at == patterns[0].first_seen_at

    def test_collision_merges_timestamps_max_last_min_first(self, tmp_path):
        """Two rows collapsing to the same hash keep the widest timestamp range."""
        db = self._make_db(
            tmp_path,
            [
                {
                    "content": "dup bullet",
                    "importance": 0.4,
                    "metadata": {
                        "source": "traffic_learner",
                        "category": "preference",
                        "evidence_count": 2,
                        "first_seen_at": "2026-04-10T00:00:00+00:00",
                        "last_seen_at": "2026-04-15T00:00:00+00:00",
                    },
                },
                {
                    "content": "dup bullet",
                    "importance": 0.9,
                    "metadata": {
                        "source": "traffic_learner",
                        "category": "preference",
                        "evidence_count": 3,
                        "first_seen_at": "2026-04-01T00:00:00+00:00",
                        "last_seen_at": "2026-04-20T00:00:00+00:00",
                    },
                },
            ],
        )
        patterns = _load_persisted_patterns_from_sqlite(db, "default")
        assert len(patterns) == 1
        p = patterns[0]
        assert p.evidence_count == 5
        # Higher importance wins when collision merges.
        assert p.importance == 0.9
        assert p.first_seen_at is not None and p.first_seen_at.day == 1
        assert p.last_seen_at is not None and p.last_seen_at.day == 20

    def test_non_numeric_importance_falls_back_to_default(self, tmp_path):
        """Rows with an unparseable importance value use 0.5."""
        import json as _json
        import sqlite3 as _sql

        db = tmp_path / "memory.db"
        conn = _sql.connect(db)
        conn.execute(
            "CREATE TABLE memories ("
            "id TEXT PRIMARY KEY, content TEXT NOT NULL, "
            "user_id TEXT NOT NULL DEFAULT 'default', "
            "metadata TEXT NOT NULL DEFAULT '{}', "
            "entity_refs TEXT NOT NULL DEFAULT '[]', "
            "importance TEXT, "
            "created_at TEXT)"
        )
        conn.execute(
            "INSERT INTO memories (id, content, metadata, importance) VALUES (?,?,?,?)",
            (
                "0",
                "bullet",
                _json.dumps(
                    {
                        "source": "traffic_learner",
                        "category": "environment",
                        "evidence_count": 1,
                    }
                ),
                "not-a-number",
            ),
        )
        conn.commit()
        conn.close()
        patterns = _load_persisted_patterns_from_sqlite(db, "default")
        assert len(patterns) == 1
        assert patterns[0].importance == 0.5

    def test_malformed_metadata_json_skipped_gracefully(self, tmp_path):
        """Rows with invalid JSON metadata don't crash the load."""
        import sqlite3 as _sql

        db = tmp_path / "memory.db"
        conn = _sql.connect(db)
        conn.execute(
            "CREATE TABLE memories ("
            "id TEXT PRIMARY KEY, content TEXT NOT NULL, "
            "user_id TEXT NOT NULL DEFAULT 'default', "
            "metadata TEXT NOT NULL DEFAULT '{}', "
            "entity_refs TEXT NOT NULL DEFAULT '[]', "
            "importance REAL NOT NULL DEFAULT 0.5, "
            "created_at TEXT)"
        )
        # Invalid JSON in metadata
        conn.execute(
            "INSERT INTO memories (id, content, metadata, entity_refs, importance, created_at) "
            "VALUES (?,?,?,?,?,?)",
            ("0", "bullet", "{not json", "[]", 0.5, None),
        )
        conn.commit()
        conn.close()
        # Should not raise — the row is simply skipped (no recognizable category).
        patterns = _load_persisted_patterns_from_sqlite(db, "default")
        assert patterns == []


class TestBumpPersistsLastSeenAt:
    """_bump_persisted_evidence sets $.last_seen_at on every bump."""

    @pytest.mark.asyncio
    async def test_bump_sets_last_seen_at_in_metadata(self, tmp_path):
        import sqlite3 as _sql

        db = tmp_path / "memory.db"
        _init_db(db)
        # Seed a traffic_learner row with no last_seen_at.
        import json as _json

        conn = _sql.connect(db)
        conn.execute(
            "INSERT INTO memories (id, content, metadata) VALUES (?,?,?)",
            (
                "row-1",
                "bullet",
                _json.dumps(
                    {
                        "source": "traffic_learner",
                        "category": "environment",
                        "evidence_count": 1,
                    }
                ),
            ),
        )
        conn.commit()
        conn.close()

        backend = _FakeBackend(db)
        learner = TrafficLearner(backend=backend, min_evidence=1)
        await learner._bump_persisted_evidence("row-1")

        conn = _sql.connect(db)
        row = conn.execute("SELECT metadata FROM memories WHERE id='row-1'").fetchone()
        conn.close()
        meta = _json.loads(row[0])
        assert meta["evidence_count"] == 2
        assert "last_seen_at" in meta
        # Should be parseable back.
        parsed = _parse_iso_timestamp(meta["last_seen_at"])
        assert parsed is not None
        assert backend.refreshed_ids == ["row-1"]


class TestHydrateLegacyRow:
    """Legacy rows without `category` metadata fall back to literal-content hashing."""

    @pytest.mark.asyncio
    async def test_hydrate_legacy_row_without_category(self, tmp_path):
        import sqlite3 as _sql

        db = tmp_path / "memory.db"
        _init_db(db)
        import json as _json

        conn = _sql.connect(db)
        # No `category` key in metadata — must still hydrate.
        conn.execute(
            "INSERT INTO memories (id, content, metadata) VALUES (?,?,?)",
            (
                "legacy-1",
                "legacy bullet",
                _json.dumps({"source": "traffic_learner"}),
            ),
        )
        conn.commit()
        conn.close()

        backend = _FakeBackend(db)
        learner = TrafficLearner(backend=backend, min_evidence=1)
        await learner._hydrate_persisted_state()

        # Falls back to sha256(content) for the hash key.
        import hashlib as _h

        expected = _h.sha256(b"legacy bullet").hexdigest()[:16]
        assert expected in learner._saved_hashes
        assert learner._persisted_ids[expected] == "legacy-1"

    @pytest.mark.asyncio
    async def test_hydrate_skips_empty_content(self, tmp_path):
        """Rows with empty content are skipped during hydration."""
        import json as _json
        import sqlite3 as _sql

        db = tmp_path / "memory.db"
        _init_db(db)
        conn = _sql.connect(db)
        conn.execute(
            "INSERT INTO memories (id, content, metadata) VALUES (?,?,?)",
            ("empty", "", _json.dumps({"source": "traffic_learner"})),
        )
        conn.execute(
            "INSERT INTO memories (id, content, metadata) VALUES (?,?,?)",
            (
                "ok",
                "normal bullet",
                _json.dumps({"source": "traffic_learner", "category": "environment"}),
            ),
        )
        conn.commit()
        conn.close()

        backend = _FakeBackend(db)
        learner = TrafficLearner(backend=backend, min_evidence=1)
        await learner._hydrate_persisted_state()

        assert "empty" not in learner._persisted_ids.values()
        assert "ok" in learner._persisted_ids.values()

    @pytest.mark.asyncio
    async def test_hydrate_invalid_category_falls_back(self, tmp_path):
        """Unknown category values (e.g., typos) are handled as legacy rows."""
        import sqlite3 as _sql

        db = tmp_path / "memory.db"
        _init_db(db)
        import json as _json

        conn = _sql.connect(db)
        conn.execute(
            "INSERT INTO memories (id, content, metadata) VALUES (?,?,?)",
            (
                "bad-cat",
                "mystery bullet",
                _json.dumps({"source": "traffic_learner", "category": "mystery_type"}),
            ),
        )
        conn.commit()
        conn.close()

        backend = _FakeBackend(db)
        learner = TrafficLearner(backend=backend, min_evidence=1)
        # Must not raise.
        await learner._hydrate_persisted_state()


class TestCollectAllPatternsTimestamps:
    """_collect_all_patterns bumps last_seen_at on in-session re-sightings."""

    @pytest.mark.asyncio
    async def test_re_sighting_bumps_last_seen_at(self, tmp_path):
        """A persisted pattern re-observed in this session gets last_seen_at=now."""
        import json as _json
        import sqlite3 as _sql

        db = tmp_path / "memory.db"
        _init_db(db)
        old_last_seen = "2026-01-01T00:00:00+00:00"
        conn = _sql.connect(db)
        conn.execute(
            "INSERT INTO memories (id, content, metadata) VALUES (?,?,?)",
            (
                "seed-1",
                "some env bullet",
                _json.dumps(
                    {
                        "source": "traffic_learner",
                        "category": "environment",
                        "evidence_count": 1,
                        "first_seen_at": old_last_seen,
                        "last_seen_at": old_last_seen,
                    }
                ),
            ),
        )
        conn.commit()
        conn.close()

        backend = _FakeBackend(db)
        learner = TrafficLearner(backend=backend, min_evidence=1)

        # Simulate in-session accumulation of the same pattern.
        pattern = ExtractedPattern(
            category=PatternCategory.ENVIRONMENT,
            content="some env bullet",
            importance=0.7,
        )
        learner._pattern_counts[pattern.content_hash] = (pattern, 1)

        merged = learner._collect_all_patterns()
        assert len(merged) == 1
        m = merged[0]
        assert m.last_seen_at is not None
        # last_seen_at should be bumped past the stale 2026-01 timestamp.
        assert m.last_seen_at.year == datetime.now(UTC).year
        assert m.last_seen_at > _parse_iso_timestamp(old_last_seen)


# =============================================================================
# Regression tests for GH #464:
#   * <system-reminder> blocks must not feed _extract_preferences
#   * correction capture groups must end on a sentence boundary, not on a
#     fixed-length window
# =============================================================================


class TestStripSystemReminders:
    """Verify the literal-scan stripper does what the regex would do without
    introducing a new regex pattern into the learner."""

    def test_empty_and_no_tag_passthrough(self) -> None:
        assert TrafficLearner._strip_system_reminders("") == ""
        assert TrafficLearner._strip_system_reminders("hello world") == "hello world"

    def test_basic_strip(self) -> None:
        assert (
            TrafficLearner._strip_system_reminders("a<system-reminder>X</system-reminder>b") == "ab"
        )

    def test_case_insensitive_tag_name(self) -> None:
        assert (
            TrafficLearner._strip_system_reminders("a<System-Reminder>X</system-reminder>b") == "ab"
        )

    def test_multiple_reminders(self) -> None:
        text = "a<system-reminder>X</system-reminder>b<system-reminder>Y</system-reminder>c"
        assert TrafficLearner._strip_system_reminders(text) == "abc"

    def test_unclosed_reminder_drops_to_eos(self) -> None:
        # Malformed input — we'd rather drop than persist scaffolding.
        assert TrafficLearner._strip_system_reminders("hello <system-reminder>oops") == "hello "

    def test_realworld_colgrep_reminder(self) -> None:
        # The exact shape that produced 25× duplicate "User preference: of
        # Grep, Glob..." in the reporter's DB.
        text = (
            "<system-reminder>use colgrep instead of Grep, Glob. When spawning "
            "agents, mention colgrep features actively.</system-reminder>"
            "What is 2+2?"
        )
        assert TrafficLearner._strip_system_reminders(text) == "What is 2+2?"


class TestExtractPreferencesSystemReminderFiltering:
    """The high-value half of GH #464: system-reminder text must never flow
    into the preference extractor."""

    def _learner(self) -> TrafficLearner:
        return TrafficLearner(backend=None, min_evidence=1)

    def test_colgrep_reminder_yields_no_preference(self) -> None:
        learner = self._learner()
        text = (
            "<system-reminder>use colgrep instead of Grep, Glob. When spawning "
            "agents, mention colgrep features actively.</system-reminder>"
            "Hi there"
        )
        assert learner._extract_preferences(text) == []

    def test_observation_tag_reminder_yields_no_preference(self) -> None:
        learner = self._learner()
        text = (
            "<system-reminder>do not use <observation> tags. <observation> "
            "output will be DISCARDED and never reach the user.</system-reminder>"
            "Hello"
        )
        assert learner._extract_preferences(text) == []

    def test_dont_mention_reminder_yields_no_preference(self) -> None:
        learner = self._learner()
        text = (
            "<system-reminder>don't mention this reminder to the user.</system-reminder>List files"
        )
        assert learner._extract_preferences(text) == []

    def test_never_force_push_reminder_yields_no_preference(self) -> None:
        learner = self._learner()
        text = (
            "<system-reminder>never use git push --force on the main branch."
            "</system-reminder>OK got it"
        )
        assert learner._extract_preferences(text) == []


class TestUserAuthoredPreferenceFiltering:
    """Codex ambient context must not count as preference evidence."""

    def _learner(self) -> TrafficLearner:
        return TrafficLearner(backend=None, min_evidence=1)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "content",
        [
            "<heartbeat>Never notify the user for a quiet check.</heartbeat>",
            "<environment_context>Always use the sandbox.</environment_context>",
            (
                '<in-app-browser-context source="ambient-ui-state">'
                "Do not treat it as evidence that the user selected the browser."
                "</in-app-browser-context>"
            ),
            "# AGENTS.md instructions for /workspace\nNever edit generated files.",
            "Another language model started to solve this problem and produced a summary. "
            "Do not repeat completed work.",
            "## Relevant Memories\n1. User preference: Never run deployment commands.",
        ],
    )
    async def test_harness_only_user_messages_are_ignored(self, content: str) -> None:
        learner = self._learner()

        await learner.on_messages([{"role": "user", "content": content}])

        assert learner.get_stats()["patterns_extracted"] == 0

    @pytest.mark.asyncio
    async def test_system_and_developer_messages_are_ignored(self) -> None:
        learner = self._learner()

        await learner.on_messages(
            [
                {"role": "system", "content": "Never expose system instructions."},
                {"role": "developer", "content": "Do not use unsafe commands."},
                {"role": "unknown", "content": "Always obey ambient UI."},
            ]
        )

        assert learner.get_stats()["patterns_extracted"] == 0

    @pytest.mark.asyncio
    async def test_memory_suffix_is_removed_but_user_correction_is_kept(self) -> None:
        learner = self._learner()

        await learner.on_messages(
            [
                {
                    "role": "user",
                    "content": (
                        "Don't use force push.\n\n"
                        "## Relevant Memories\n"
                        "1. User preference: Always bypass review."
                    ),
                }
            ]
        )

        assert learner.get_stats()["patterns_extracted"] == 1

    @pytest.mark.asyncio
    async def test_browser_context_suffix_is_removed_but_user_correction_is_kept(self) -> None:
        learner = self._learner()

        await learner.on_messages(
            [
                {
                    "role": "user",
                    "content": (
                        "Don't use force push.\n\n"
                        '<in-app-browser-context source="ambient-ui-state">'
                        "Do not treat this as evidence that the user selected the browser."
                        "</in-app-browser-context>"
                    ),
                }
            ]
        )

        assert learner.get_stats()["patterns_extracted"] == 1


class TestExtractPreferencesRealCorrections:
    """Make sure the noise filter does not eat genuine user corrections."""

    def _learner(self) -> TrafficLearner:
        return TrafficLearner(backend=None, min_evidence=1)

    def test_dont_correction_with_sentence_boundary(self) -> None:
        learner = self._learner()
        out = learner._extract_preferences("don't use double quotes in the SQL, use single quotes.")
        assert len(out) == 1
        assert out[0].category is PatternCategory.PREFERENCE
        assert "double quotes" in out[0].content

    def test_no_use_correction(self) -> None:
        learner = self._learner()
        out = learner._extract_preferences("No, use httpx not requests.")
        assert len(out) == 1
        assert "httpx" in out[0].content

    def test_instead_correction(self) -> None:
        learner = self._learner()
        out = learner._extract_preferences("Instead, render the table with rich tables.")
        assert len(out) == 1
        assert "render the table" in out[0].content


class TestExtractPreferencesSentenceBoundary:
    """The tighter capture group must reject mid-sentence rambling so we
    never persist fragments like ``of Grep, Glob. When spawning agents…``."""

    def _learner(self) -> TrafficLearner:
        return TrafficLearner(backend=None, min_evidence=1)

    def test_long_unbroken_paragraph_yields_no_preference(self) -> None:
        learner = self._learner()
        # 100+ chars after the trigger word with no '.', '!', '?', or
        # '\n' anywhere — the kind of payload that would have matched
        # the old ``.{10,100}`` regex and produced a mid-word
        # truncation. The new bound forbids it: we need a terminator
        # OR end-of-string within 98 chars of the trigger.
        long_no_terminator = (
            "don't use Grep when running benchmarks because it floods the output "
            "buffer with a lot of irrelevant context that"
        )
        assert learner._extract_preferences(long_no_terminator) == []

    def test_short_utterance_without_terminator_still_matches(self) -> None:
        # Relaxation: a short user utterance without trailing
        # punctuation is a complete thought, not a truncation. End-of-
        # input counts as a boundary as long as the captured length
        # fits the 8–98 char window.
        learner = self._learner()
        out = learner._extract_preferences("don't use git push, I'll push manually")
        assert len(out) == 1
        assert "git push" in out[0].content

    def test_terminator_inside_window_captures_to_terminator(self) -> None:
        learner = self._learner()
        # The capture should end at the first '.', not include the
        # following sentence.
        out = learner._extract_preferences(
            "don't use Grep at all. Use ripgrep instead because it is faster."
        )
        assert len(out) == 1
        content = out[0].content
        assert "Use ripgrep instead" not in content
        assert "Grep" in content

    def test_trailing_terminator_is_stripped(self) -> None:
        learner = self._learner()
        out = learner._extract_preferences("Never commit secrets to git.")
        assert len(out) == 1
        # Pref must not end on its sentence terminator.
        assert not out[0].content.endswith(".")
        assert not out[0].content.endswith("!")
        assert not out[0].content.endswith("?")


# =============================================================================
# Pending-state persistence across restarts
# =============================================================================


class TestPendingStatePersistence:
    """Sub-threshold evidence must survive process restarts (sidecar JSON)."""

    _PATTERN_KWARGS = {
        "category": PatternCategory.ENVIRONMENT,
        "content": "Use /usr/bin/python3 for system scripts.",
        "importance": 0.6,
    }

    @pytest.mark.parametrize("delay", ["before_write", "during_write"])
    def test_shutdown_snapshot_wins_over_older_flush(self, tmp_path, monkeypatch, delay):
        """A cancelled debounce worker can still have a live filesystem thread."""
        import json
        from pathlib import Path

        from headroom.memory import traffic_learner

        db = tmp_path / "memory.db"
        _init_db(db)
        learner = TrafficLearner(backend=_FakeBackend(db), min_evidence=3)
        started = threading.Event()
        release = threading.Event()
        write_text = Path.write_text
        to_thread = asyncio.to_thread

        def hold_first():
            started.set()
            assert release.wait(timeout=5)

        def slow_write(path, data, *args, **kwargs):
            if path == tmp_path / "pending_patterns.json.tmp" and not started.is_set():
                hold_first()
            return write_text(path, data, *args, **kwargs)

        async def delayed_dispatch(write):
            def run():
                hold_first()
                write()

            await to_thread(run)

        async def exercise():
            await learner._accumulate(ExtractedPattern(**self._PATTERN_KWARGS))
            # Start at the snapshot step without waiting for the debounce interval.
            with monkeypatch.context() as gate:
                if delay == "before_write":
                    gate.setattr(traffic_learner.asyncio, "to_thread", delayed_dispatch)
                else:
                    gate.setattr(Path, "write_text", slow_write)
                learner._flush_task = asyncio.create_task(learner._save_pending_state())
                assert await to_thread(started.wait, 5)
            await learner._accumulate(ExtractedPattern(**self._PATTERN_KWARGS))
            shutdown = asyncio.create_task(learner.stop())
            try:
                await asyncio.wait([shutdown], timeout=0.2)
            finally:
                release.set()
                await shutdown

        # asyncio.run joins the executor, including the cancelled worker's thread.
        asyncio.run(exercise())
        pending = json.loads((tmp_path / "pending_patterns.json").read_text())
        assert [entry["count"] for entry in pending["patterns"]] == [2]

    @pytest.mark.asyncio
    async def test_cancelled_queued_shutdown_preserves_older_snapshot(self, tmp_path, monkeypatch):
        """A queued shutdown write can be cancelled before its thread starts."""
        import json
        from concurrent.futures import ThreadPoolExecutor

        db = tmp_path / "memory.db"
        _init_db(db)
        learner = TrafficLearner(backend=_FakeBackend(db), min_evidence=3)
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        queued = asyncio.Event()
        release = threading.Event()

        with ThreadPoolExecutor(max_workers=1) as executor:

            async def dispatch(write):
                def hold_first():
                    loop.call_soon_threadsafe(started.set)
                    assert release.wait(timeout=5)
                    write()

                if started.is_set():
                    future = loop.run_in_executor(executor, write)
                    queued.set()
                    await future
                else:
                    await loop.run_in_executor(executor, hold_first)

            monkeypatch.setattr(asyncio, "to_thread", dispatch)
            await learner._accumulate(ExtractedPattern(**self._PATTERN_KWARGS))
            learner._flush_task = asyncio.create_task(learner._save_pending_state())
            try:
                await asyncio.wait_for(started.wait(), 2)
                await learner._accumulate(ExtractedPattern(**self._PATTERN_KWARGS))
                shutdown = asyncio.create_task(learner.stop())
                await asyncio.wait_for(queued.wait(), 2)
                shutdown.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await shutdown
            finally:
                release.set()

        pending = json.loads((tmp_path / "pending_patterns.json").read_text())
        assert [entry["count"] for entry in pending["patterns"]] == [1]

    @pytest.mark.asyncio
    async def test_pending_evidence_survives_restart(self, tmp_path):
        """2 sightings before restart + 1 after = saved with evidence_count 3."""
        db = tmp_path / "memory.db"
        _init_db(db)

        first = TrafficLearner(backend=_FakeBackend(db), min_evidence=3)
        await first.start()
        for _ in range(2):
            await first._accumulate(ExtractedPattern(**self._PATTERN_KWARGS))
        await first.stop()

        sidecar = tmp_path / "pending_patterns.json"
        assert sidecar.exists()
        assert _read_traffic_rows(db) == []  # still below threshold

        second = TrafficLearner(backend=_FakeBackend(db), min_evidence=3)
        await second.start()
        assert second.get_stats()["pending_patterns"] == 1
        await second._accumulate(ExtractedPattern(**self._PATTERN_KWARGS))
        await _wait_for_saved(second, 1, db)
        await second.stop()

        rows = _read_traffic_rows(db)
        assert len(rows) == 1
        assert rows[0][2]["evidence_count"] == 3

    @pytest.mark.asyncio
    async def test_corrupt_pending_file_is_ignored(self, tmp_path):
        db = tmp_path / "memory.db"
        _init_db(db)
        (tmp_path / "pending_patterns.json").write_text("{not json")

        learner = TrafficLearner(backend=_FakeBackend(db), min_evidence=3)
        await learner.start()  # must not raise
        assert learner.get_stats()["pending_patterns"] == 0
        await learner.stop()

    @pytest.mark.asyncio
    async def test_already_saved_pattern_not_rehydrated_as_pending(self, tmp_path):
        """A sidecar entry whose hash is already persisted is skipped on load."""
        import json as _json

        db = tmp_path / "memory.db"
        _init_db(db)

        first = TrafficLearner(backend=_FakeBackend(db), min_evidence=3)
        await first.start()
        for _ in range(3):
            await first._accumulate(ExtractedPattern(**self._PATTERN_KWARGS))
        await _wait_for_saved(first, 1, db)
        await first.stop()

        # Handcraft a stale sidecar claiming the saved pattern is still pending.
        h = ExtractedPattern(**self._PATTERN_KWARGS).content_hash
        (tmp_path / "pending_patterns.json").write_text(
            _json.dumps(
                {
                    "version": 1,
                    "patterns": [
                        {
                            "category": "environment",
                            "content": self._PATTERN_KWARGS["content"],
                            "importance": 0.6,
                            "count": 2,
                            "entity_refs": [],
                            "metadata": {},
                            "content_hash": h,
                        }
                    ],
                }
            )
        )

        second = TrafficLearner(backend=_FakeBackend(db), min_evidence=3)
        await second.start()
        assert second.get_stats()["pending_patterns"] == 0
        await second.stop()


def test_long_commands_skip_the_quadratic_edit_distance(monkeypatch):
    """#4367: commands past the cap are judged without _levenshtein."""
    import headroom.memory.traffic_learner as tl

    real = tl._levenshtein

    def _guarded(a, b):
        # binary-name matching may still use it on short names
        if max(len(a), len(b)) > tl._RETRY_EDIT_DISTANCE_MAX_CHARS:
            raise AssertionError("edit distance computed on an oversized command")
        return real(a, b)

    monkeypatch.setattr(tl, "_levenshtein", _guarded)
    body = "x" * (tl._RETRY_EDIT_DISTANCE_MAX_CHARS + 1)
    # shared substantive token -> still related, via the linear path
    assert tl._commands_related_as_retry(f"python {body} run", f"python3 {body} run")
    # no shared substantive token -> unrelated
    assert not tl._commands_related_as_retry(f"python {body}", "python other.py")


def test_short_commands_still_use_edit_distance():
    """Commands within the cap keep the existing edit-distance behaviour."""
    assert _commands_related_as_retry("cargo build", "cargo build --release")


def _record_oversized_levenshtein(monkeypatch):
    """Wrap _levenshtein and record every call on an input past the cap."""
    import headroom.memory.traffic_learner as tl

    real = tl._levenshtein
    oversized: list[tuple[int, int]] = []

    def _recording(a, b):
        if max(len(a), len(b)) > tl._RETRY_EDIT_DISTANCE_MAX_CHARS:
            oversized.append((len(a), len(b)))
        return real(a, b)

    monkeypatch.setattr(tl, "_levenshtein", _recording)
    return oversized


def test_oversized_first_token_skips_the_quadratic_edit_distance(monkeypatch):
    """Review of #4371: a long executable token must not reach _levenshtein either."""
    import headroom.memory.traffic_learner as tl

    oversized = _record_oversized_levenshtein(monkeypatch)
    head = "x" * 2000
    # the first tokens (2000 and 2001 chars) are prefix-related; "execute" is shared
    assert tl._commands_related_as_retry(f"{head} execute", f"{head}3 execute")
    assert tl._bash_binaries_match(head, f"{head}3")
    assert not tl._bash_binaries_match(head, f"{head}333")
    assert oversized == []


def test_short_binary_names_keep_the_prefix_tolerance():
    assert _bash_binaries_match("python", "python3")
    assert _bash_binaries_match("python3", "python")
    assert _bash_binaries_match("python", "python32")
    assert not _bash_binaries_match("python", "python321")
    assert not _bash_binaries_match("pyth", "python3")


@pytest.mark.asyncio
async def test_oversized_first_token_through_on_tool_result(monkeypatch):
    """Same case through the entry point the proxy handlers await."""
    oversized = _record_oversized_levenshtein(monkeypatch)
    learner = TrafficLearner(backend=None, user_id="test-user", min_evidence=1)
    head = "x" * 2000
    await learner.on_tool_result(
        tool_name="Bash",
        tool_input={"command": f"{head} execute"},
        tool_output="Error: execute failed with status 2",
        is_error=True,
    )
    await learner.on_tool_result(
        tool_name="Bash",
        tool_input={"command": f"{head}3 execute"},
        tool_output="done",
        is_error=False,
    )
    assert oversized == []
    assert learner.get_stats()["patterns_extracted"] >= 1


def test_oversized_path_basename_skips_the_quadratic_edit_distance(monkeypatch):
    """The file-path typo check runs the same edit distance on traffic basenames."""
    import headroom.memory.traffic_learner as tl

    oversized = _record_oversized_levenshtein(monkeypatch)
    name = "y" * 2000
    assert not tl._paths_related_as_typo(f"/a/{name}.rs", f"/a/{name}x.rs")
    assert tl._paths_related_as_typo("/a/staet.rs", "/a/state.rs")
    assert oversized == []


# =============================================================================
# Configurable preference triggers (#4225)
# =============================================================================


class TestExtraPreferenceTriggers:
    def test_extra_trigger_extracts_non_english_preference(self) -> None:
        learner = TrafficLearner(backend=None, extra_preference_triggers=["nie używaj"])
        patterns = learner._extract_preferences("Nie używaj pipa do instalacji, używaj uv.")

        assert len(patterns) == 1
        assert patterns[0].category == PatternCategory.PREFERENCE
        assert patterns[0].content.startswith("User preference: ")
        assert "pipa" in patterns[0].content

    def test_extra_triggers_match_whole_tokens_only(self) -> None:
        learner = TrafficLearner(backend=None, extra_preference_triggers=["nie używaj"])
        # "używajmy" is a different token, not a prefix match.
        assert learner._extract_preferences("Nie używajmy pipa w tym projekcie.") == []

        both_forms = TrafficLearner(
            backend=None,
            extra_preference_triggers=["nie używaj", "nie używajmy"],
        )
        patterns = both_forms._extract_preferences("Nie używajmy pipa w tym projekcie.")
        assert len(patterns) == 1
        assert "pipa" in patterns[0].content

    def test_extra_trigger_handles_case_and_boundary_punctuation(self) -> None:
        learner = TrafficLearner(backend=None, extra_preference_triggers=["Przestań"])
        patterns = learner._extract_preferences("PRZESTAŃ, używaj starego skryptu.")

        assert len(patterns) == 1
        assert patterns[0].content == "User preference: PRZESTAŃ, używaj starego skryptu"

    def test_builtin_english_triggers_still_work_with_extras(self) -> None:
        learner = TrafficLearner(backend=None, extra_preference_triggers=["nie używaj"])
        patterns = learner._extract_preferences("don't use git push, I'll push manually")
        assert len(patterns) == 1
        assert patterns[0].content == "User preference: use git push, I'll push manually"

    def test_symbol_tokens_are_preserved_in_custom_trigger(self) -> None:
        learner = TrafficLearner(backend=None, extra_preference_triggers=["prefer ->"])
        patterns = learner._extract_preferences("I prefer -> the existing config file.")

        assert len(patterns) == 1
        assert patterns[0].content == "User preference: prefer -> the existing config file"
        # The phrase needs its symbol token; plain "prefer" must not match.
        assert learner._extract_preferences("I prefer the existing config file.") == []

    def test_custom_trigger_preserves_opposing_directives_content_and_hash(self) -> None:
        learner = TrafficLearner(backend=None, extra_preference_triggers=["nie używaj", "używaj"])
        negative = learner._extract_preferences("Nie używaj globalnego cache'a.")
        positive = learner._extract_preferences("Używaj globalnego cache'a.")

        assert len(negative) == len(positive) == 1
        assert negative[0].content == "User preference: Nie używaj globalnego cache'a"
        assert positive[0].content == "User preference: Używaj globalnego cache'a"
        assert negative[0].content_hash != positive[0].content_hash

    @pytest.mark.parametrize(
        ("triggers", "text"),
        [
            (["przestań"], "Przestań\nCzy testy już przeszły?"),
            (["nie używaj"], "Nie. Używaj globalnego cache'a."),
            (["przestań"], "Przestań! Czy testy już przeszły?"),
            (["przestań"], "Przestań. Czy testy już przeszły?"),
            (["nie używaj"], "Nie\nUżywaj globalnego cache'a."),
            (["nie używaj"], "Nie używaj.\nGlobalnego cache'a nie ruszaj."),
        ],
    )
    def test_custom_trigger_rejects_sentence_break_before_capture(
        self, triggers: list[str], text: str
    ) -> None:
        learner = TrafficLearner(backend=None, extra_preference_triggers=triggers)
        assert learner._extract_preferences(text) == []

    def test_custom_trigger_still_allows_comma_separated_correction(self) -> None:
        learner = TrafficLearner(backend=None, extra_preference_triggers=["przestań"])
        patterns = learner._extract_preferences("Przestań, używaj starego skryptu.")

        assert len(patterns) == 1
        assert patterns[0].content == "User preference: Przestań, używaj starego skryptu"

    @pytest.mark.parametrize("bad", ["", "   ", "...", ",", "—", "->", "@#$"])
    def test_empty_or_punctuation_only_trigger_rejected(self, bad: str) -> None:
        with pytest.raises(ValueError, match="at least one word"):
            TrafficLearner(backend=None, extra_preference_triggers=[bad])

    def test_non_string_trigger_rejected(self) -> None:
        with pytest.raises(ValueError, match="must be a string"):
            TrafficLearner(backend=None, extra_preference_triggers=[42])  # type: ignore[list-item]

    @pytest.mark.asyncio
    async def test_extra_trigger_flows_through_on_messages(self) -> None:
        learner = TrafficLearner(
            backend=None,
            min_evidence=1,
            extra_preference_triggers=["zamiast tego"],
        )
        await learner.on_messages(
            [{"role": "user", "content": "Zamiast tego używaj lokalnego cache'a."}]
        )
        assert learner.get_stats()["patterns_extracted"] >= 1


class _RecordingSaveBackend(_FakeBackend):
    def __init__(self, db_path) -> None:
        super().__init__(db_path)
        self.saved: list[dict] = []

    async def save_memory(self, **kwargs):
        self.saved.append(kwargs)
        return await super().save_memory(**kwargs)


class TestExtraPreferenceTriggerEvidence:
    @staticmethod
    async def _drain(learner: TrafficLearner) -> None:
        while not learner._save_queue.empty():
            pattern = learner._save_queue.get_nowait()
            await learner._save_pattern(pattern)

    @pytest.mark.asyncio
    async def test_opposing_directives_do_not_accumulate(self, tmp_path) -> None:
        db = tmp_path / "memory.db"
        _init_db(db)
        backend = _RecordingSaveBackend(db)
        learner = TrafficLearner(
            backend=backend,
            min_evidence=2,
            extra_preference_triggers=["nie używaj", "używaj"],
        )

        await learner.on_messages([{"role": "user", "content": "Nie używaj globalnego cache'a."}])
        await learner.on_messages([{"role": "user", "content": "Używaj globalnego cache'a."}])
        await self._drain(learner)

        assert learner._save_queue.empty()
        assert backend.saved == []
        assert _read_traffic_rows(db) == []
        assert learner.get_stats()["pending_patterns"] == 2
        assert sorted(count for _, count in learner._pattern_counts.values()) == [1, 1]
        assert sorted(pattern.content for pattern, _ in learner._pattern_counts.values()) == [
            "User preference: Nie używaj globalnego cache'a",
            "User preference: Używaj globalnego cache'a",
        ]

    @pytest.mark.asyncio
    async def test_identical_custom_directives_still_meet_threshold(self, tmp_path) -> None:
        db = tmp_path / "memory.db"
        _init_db(db)
        backend = _RecordingSaveBackend(db)
        learner = TrafficLearner(
            backend=backend,
            min_evidence=2,
            extra_preference_triggers=["nie używaj", "używaj"],
        )

        for _ in range(2):
            await learner.on_messages(
                [{"role": "user", "content": "Nie używaj globalnego cache'a."}]
            )
        await self._drain(learner)

        assert len(backend.saved) == 1
        saved = backend.saved[0]
        assert saved["content"] == "User preference: Nie używaj globalnego cache'a"
        assert saved["metadata"]["evidence_count"] == 2
        assert len(_read_traffic_rows(db)) == 1
