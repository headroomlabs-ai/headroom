"""Tests for the Codex read-pattern audit (headroom.audit.codex)."""

from __future__ import annotations

import json

import pytest

from headroom.audit.codex import audit_codex, classify_command, render_codex_text


class TestClassifier:
    @pytest.mark.parametrize(
        ("cmd", "category", "partial"),
        [
            ("cat src/foo.py", "read", False),
            ("sed -n '1,200p' src/foo.py", "read", True),
            ("bat src/foo.py --lines 10-50", "read", True),
            ("head -50 src/foo.py", "read", True),
            ("nl headroom/config.py", "read", False),
            ("rg -n 'def apply' headroom/", "search", False),
            ("grep -rn pattern .", "search", False),
            ("git diff HEAD~1", "git", False),
            ("apply_patch <<'EOF'\n*** Begin Patch\nEOF", "edit", False),
            ("pytest tests/ -x -q", "build/test", False),
            ("echo hello", "other", False),
        ],
    )
    def test_categories(self, cmd, category, partial):
        cat, _path, is_partial = classify_command(cmd)
        assert cat == category
        if category == "read":
            assert is_partial == partial

    def test_path_extraction_and_workdir(self):
        _, path, _ = classify_command("cat src/foo.py", workdir="/repo")
        assert path == "/repo/src/foo.py"
        _, path, _ = classify_command("cat /abs/foo.py", workdir="/repo")
        assert path == "/abs/foo.py"

    def test_sed_range_not_mistaken_for_path(self):
        _, path, _ = classify_command("sed -n '5,30p' headroom/config.py")
        assert path == "headroom/config.py"

    def test_compound_command_with_read(self):
        cat, path, _ = classify_command("cat foo.py | grep def", workdir="/r")
        assert cat == "read"
        assert path == "/r/foo.py"

    @pytest.mark.parametrize(
        ("cmd", "expected"),
        [
            (
                "apply_patch <<'PATCH'\n*** Begin Patch\n*** Update File: src/foo.py\n@@\n*** End Patch\nPATCH",
                "/repo/src/foo.py",
            ),
            ("sed -i 's/old/new/' src/foo.py", "/repo/src/foo.py"),
            ("echo ok >> src/foo.py", "/repo/src/foo.py"),
            ("echo ok >>src/foo.py", "/repo/src/foo.py"),
            ("printf 'x' | tee src/foo.py", "/repo/src/foo.py"),
            ("cat <<'EOF' > src/foo.py\nx\nEOF", "/repo/src/foo.py"),
        ],
    )
    def test_edit_path_extraction(self, cmd, expected):
        cat, path, partial = classify_command(cmd, workdir="/repo")
        assert cat == "edit"
        assert path == expected
        assert partial is False


def _call(call_id: str, cmd: str, workdir: str = "/repo") -> str:
    return json.dumps(
        {
            "payload": {
                "type": "function_call",
                "name": "exec_command",
                "call_id": call_id,
                "arguments": json.dumps({"cmd": cmd, "workdir": workdir}),
            }
        }
    )


def _output(call_id: str, text: str) -> str:
    return json.dumps(
        {"payload": {"type": "function_call_output", "call_id": call_id, "output": text}}
    )


@pytest.fixture
def codex_dir(tmp_path):
    content = "line\n" * 600  # 3000B — over the maturation floor
    lines = [
        _call("c1", "cat src/foo.py"),
        _output("c1", content),
        _call("c2", "sed -n '1,100p' src/foo.py"),  # partial re-read, same path
        _output("c2", content[:500]),
        _call("c3", "rg -n 'def ' src/"),
        _output("c3", "src/foo.py:1:def x():"),
        _call("c4", "bat src/bar.py --lines 1-50"),
        _output("c4", "bar content " * 10),
    ]
    sessions = tmp_path / "sessions" / "2026" / "06"
    sessions.mkdir(parents=True)
    (sessions / "rollout-1.jsonl").write_text("\n".join(lines))
    return tmp_path / "sessions"


class TestAuditCodex:
    def test_metrics(self, codex_dir):
        r = audit_codex(codex_dir)
        assert r.sessions == 1
        assert r.exec_calls == 4
        assert r.read_calls == 3  # c1, c2, c4
        assert r.reads_partial == 2  # c2 (sed range), c4 (--lines)
        assert r.rereads_same_path == 1  # c2 re-reads foo.py
        assert r.distinct_files_read == 2
        assert r.reads_over_floor == 1  # c1 (3000B)
        assert r.calls_by_category["search"] == 1
        assert r.bytes_by_category["read"] > r.bytes_by_category["search"]

    def test_render_runs(self, codex_dir):
        out = render_codex_text(audit_codex(codex_dir))
        assert "codex read-pattern audit" in out
        assert "partial slices" in out

    def test_empty_dir(self, tmp_path):
        assert audit_codex(tmp_path).sessions == 0


class TestCodexMaturationSim:
    def test_metrics(self, codex_dir):
        from headroom.audit.maturation import simulate_codex_maturation

        r = simulate_codex_maturation(codex_dir)
        assert r.read_calls == 3
        assert r.rereads_any == 1
        assert r.rereads_partial == 1
        assert r.big_reads == 1
        assert r.never_touched_again == 0
        assert r.next_touch_p50 == 1

    def test_cli_codex_simulate_maturation(self, codex_dir):
        from click.testing import CliRunner

        from headroom.cli.main import main

        runner = CliRunner()
        res = runner.invoke(
            main, ["audit-reads", "--codex", "--path", str(codex_dir), "--simulate-maturation"]
        )
        assert res.exit_code == 0, res.output
        assert "codex read-pattern audit" in res.output
        assert "maturation simulation" in res.output
        assert "re-reads: 1/3" in res.output

        res = runner.invoke(
            main,
            [
                "audit-reads",
                "--codex",
                "--path",
                str(codex_dir),
                "--simulate-maturation",
                "--format",
                "json",
            ],
        )
        assert res.exit_code == 0, res.output
        data = json.loads(res.output)
        assert data["read_calls"] == 3
        assert data["maturation_simulation"]["read_calls"] == 3
        assert data["maturation_simulation"]["rereads_any"] == 1

    def test_edit_risk_metrics_from_codex_mutations(self, tmp_path):
        from headroom.audit.maturation import simulate_codex_maturation

        lines = [
            _call("c1", "cat src/foo.py"),
            _output("c1", "line\n" * 600),
            _call("c2", "rg -n TODO src"),
            _output("c2", "src/foo.py:1:TODO"),
            _call("c3", "sed -i 's/TODO/done/' src/foo.py"),
            _output("c3", ""),
            _call(
                "c4",
                "apply_patch <<'PATCH'\n*** Begin Patch\n*** Update File: src/bar.py\n@@\n*** End Patch\nPATCH",
            ),
            _output("c4", "Done!"),
        ]
        sessions = tmp_path / "sessions"
        sessions.mkdir()
        (sessions / "rollout.jsonl").write_text("\n".join(lines))

        r = simulate_codex_maturation(sessions)
        assert r.edits_with_prior_read == 1
        assert r.edits_without_prior_read == 1
        assert r.at_risk_edits[1] == 1
        assert r.at_risk_edits[2] == 0


class TestCli:
    def test_cli_codex_mode(self, codex_dir):
        from click.testing import CliRunner

        from headroom.cli.main import main

        runner = CliRunner()
        res = runner.invoke(main, ["audit-reads", "--codex", "--path", str(codex_dir)])
        assert res.exit_code == 0, res.output
        assert "codex read-pattern audit" in res.output

        res = runner.invoke(
            main, ["audit-reads", "--codex", "--path", str(codex_dir), "--format", "json"]
        )
        assert res.exit_code == 0
        assert json.loads(res.output)["read_calls"] == 3


def _shell_command_call(call_id: str, command: str, workdir: str = "/repo") -> str:
    return json.dumps(
        {
            "payload": {
                "type": "function_call",
                "name": "shell_command",
                "call_id": call_id,
                "arguments": json.dumps(
                    {"command": command, "workdir": workdir, "timeout_ms": 10000}
                ),
            }
        }
    )


class TestCodexShellCommandSupport:
    """Regression tests for headroomlabs-ai/headroom#5442 (shell_command support)."""

    def test_audit_and_maturation_count_shell_command_calls(self, tmp_path):
        from headroom.audit.maturation import simulate_codex_maturation

        content = "line\n" * 600
        lines = [
            _shell_command_call("s1", "cat src/foo.py"),
            _output("s1", content),
            _shell_command_call("s2", "sed -n '1,50p' src/foo.py"),
            _output("s2", content[:300]),
            _shell_command_call("s3", "rg -n 'def ' src/"),
            _output("s3", "src/foo.py:1:def x():"),
        ]
        sessions = tmp_path / "sessions" / "2026" / "12"
        sessions.mkdir(parents=True)
        (sessions / "rollout-shell.jsonl").write_text("\n".join(lines))

        r = audit_codex(tmp_path / "sessions")
        assert r.sessions == 1
        assert r.exec_calls == 3
        assert r.read_calls == 2
        assert r.reads_partial == 1
        assert r.rereads_same_path == 1
        assert r.calls_by_category["search"] == 1

        m = simulate_codex_maturation(tmp_path / "sessions")
        assert m.read_calls == 2
        assert m.rereads_any == 1
        assert m.rereads_partial == 1
        assert m.big_reads == 1

    def test_learn_normalizes_shell_command_to_bash(self):
        from headroom.learn._shared import normalize_tool_name
        from headroom.learn.plugins.codex import _normalize_codex_tool

        assert normalize_tool_name("shell_command") == "Bash"
        tool, args = _normalize_codex_tool(
            "shell_command", {"command": "pytest -q", "workdir": "/repo", "timeout_ms": 10000}
        )
        assert tool == "Bash"
        assert args["command"] == "pytest -q"

    def test_shell_command_preserves_direct_argv_and_unwraps_shell_wrappers(self, tmp_path):
        from headroom.audit.maturation import simulate_codex_maturation
        from headroom.learn.plugins.codex import _normalize_codex_tool

        # Direct argv must keep executable ("cat README.md"), not drop to "README.md"
        tool_direct, args_direct = _normalize_codex_tool(
            "shell_command", {"command": ["cat", "README.md"], "workdir": "/repo"}
        )
        assert tool_direct == "Bash"
        assert args_direct["command"] == "cat README.md"

        # Shell wrapper unwraps script argument
        tool_wrap, args_wrap = _normalize_codex_tool(
            "shell_command", {"command": ["bash", "-lc", "sed -n '1,20p' README.md"]}
        )
        assert tool_wrap == "Bash"
        assert args_wrap["command"] == "sed -n '1,20p' README.md"

        content = "line\n" * 600
        lines = [
            json.dumps(
                {
                    "payload": {
                        "type": "function_call",
                        "name": "shell_command",
                        "call_id": "a1",
                        "arguments": json.dumps({"command": ["cat", "README.md"], "workdir": "/repo"}),
                    }
                }
            ),
            _output("a1", content),
            json.dumps(
                {
                    "payload": {
                        "type": "function_call",
                        "name": "shell_command",
                        "call_id": "a2",
                        "arguments": json.dumps(
                            {"command": ["bash", "-lc", "sed -n '1,20p' README.md"], "workdir": "/repo"}
                        ),
                    }
                }
            ),
            _output("a2", content[:200]),
        ]
        sessions = tmp_path / "sessions" / "2026" / "12"
        sessions.mkdir(parents=True)
        (sessions / "rollout-argv.jsonl").write_text("\n".join(lines))

        r = audit_codex(tmp_path / "sessions")
        assert r.exec_calls == 2
        assert r.read_calls == 2
        assert r.reads_partial == 1
        assert r.rereads_same_path == 1

        m = simulate_codex_maturation(tmp_path / "sessions")
        assert m.read_calls == 2
        assert m.rereads_any == 1


    def test_shell_startup_options_and_literal_argv_redirection(self, tmp_path):
        from headroom.audit.codex import classify_codex_call
        from headroom.audit.maturation import simulate_codex_maturation

        # Bash startup flags before -c must still unwrap the script
        cat, fpath, partial = classify_codex_call(
            {
                "name": "shell_command",
                "arguments": json.dumps(
                    {
                        "command": ["bash", "--noprofile", "--norc", "-c", "cat src/foo.py"],
                        "workdir": "/repo",
                    }
                ),
            }
        )
        assert (cat, fpath, partial) == ("read", "/repo/src/foo.py", False)

        # Direct argv sed filter containing " > " is a literal argument, NOT shell redirection
        cat2, fpath2, partial2 = classify_codex_call(
            {
                "name": "shell_command",
                "arguments": json.dumps(
                    {
                        "command": ["sed", "-n", "/a > b/p", "src/foo.py"],
                        "workdir": "/repo",
                    }
                ),
            }
        )
        assert (cat2, fpath2, partial2) == ("read", "/repo/src/foo.py", True)

        # Shell-wrapped redirection is STILL classified as an edit
        cat3, fpath3, _ = classify_codex_call(
            {
                "name": "shell_command",
                "arguments": json.dumps(
                    {
                        "command": ["bash", "-l", "-c", "echo ok >> src/foo.py"],
                        "workdir": "/repo",
                    }
                ),
            }
        )
        assert (cat3, fpath3) == ("edit", "/repo/src/foo.py")

        content = "line\n" * 600
        lines = [
            json.dumps(
                {
                    "payload": {
                        "type": "function_call",
                        "name": "shell_command",
                        "call_id": "b1",
                        "arguments": json.dumps(
                            {
                                "command": ["bash", "--noprofile", "-c", "cat src/foo.py"],
                                "workdir": "/repo",
                            }
                        ),
                    }
                }
            ),
            _output("b1", content),
            json.dumps(
                {
                    "payload": {
                        "type": "function_call",
                        "name": "shell_command",
                        "call_id": "b2",
                        "arguments": json.dumps(
                            {
                                "command": ["sed", "-n", "/a > b/p", "src/foo.py"],
                                "workdir": "/repo",
                            }
                        ),
                    }
                }
            ),
            _output("b2", content[:200]),
        ]
        sessions = tmp_path / "sessions" / "2026" / "12"
        sessions.mkdir(parents=True)
        (sessions / "rollout-opts.jsonl").write_text("\n".join(lines))

        r = audit_codex(tmp_path / "sessions")
        assert r.read_calls == 2
        assert r.reads_partial == 1
        assert r.rereads_same_path == 1
        assert r.calls_by_category.get("edit", 0) == 0

        m = simulate_codex_maturation(tmp_path / "sessions")
        assert m.read_calls == 2
        assert m.rereads_any == 1

    @pytest.mark.parametrize(
        ("command", "expected"),
        [
            # Existing exec_command pipeline regression reported by reviewer
            ("sed -n '1,20p' src/foo.py | grep -f patterns.txt", ("read", "/repo/src/foo.py", True)),
            # Quoted pipe and redirect inside sed filter must stay in first segment
            ("sed -n '/a | b > c/p' src/foo.py | grep -f patterns.txt", ("read", "/repo/src/foo.py", True)),
            # Direct argv sed filter with > and |
            (["sed", "-n", "/a | b > c/p", "src/foo.py"], ("read", "/repo/src/foo.py", True)),
            # Bash -c -- and -co pipefail with and without positional args
            (["bash", "-c", "--", "cat src/foo.py"], ("read", "/repo/src/foo.py", False)),
            (["bash", "-co", "pipefail", "cat src/foo.py"], ("read", "/repo/src/foo.py", False)),
            (["bash", "-co", "pipefail", "--", "cat src/foo.py", "_", "arg1"], ("read", "/repo/src/foo.py", False)),
            (["bash", "--noprofile", "--norc", "-c", "cat src/foo.py", "_", "arg1"], ("read", "/repo/src/foo.py", False)),
            (["cmd.exe", "/d", "/c", "cat src/foo.py"], ("read", "/repo/src/foo.py", False)),
            (["pwsh", "-NoProfile", "-Command", "cat src/foo.py"], ("read", "/repo/src/foo.py", False)),
            # Shell-wrapped edit still classified as edit
            (["bash", "-co", "pipefail", "echo ok >> src/foo.py"], ("edit", "/repo/src/foo.py", False)),
        ],
    )
    def test_sed_pipeline_and_bash_option_matrix(self, command, expected):
        from headroom.audit.codex import classify_codex_call
        from headroom.learn.plugins.codex import _normalize_codex_tool

        if isinstance(command, str):
            payload = {
                "name": "exec_command",
                "arguments": json.dumps({"cmd": command, "workdir": "/repo"}),
            }
        else:
            payload = {
                "name": "shell_command",
                "arguments": json.dumps({"command": command, "workdir": "/repo"}),
            }
            tool, args = _normalize_codex_tool("shell_command", {"command": command})
            assert tool == "Bash"
            assert "src/foo.py" in args["command"]
        assert classify_codex_call(payload) == expected

    def test_sed_pipeline_preserves_reread_in_audit_and_maturation(self, tmp_path):
        from headroom.audit.maturation import simulate_codex_maturation

        content = "line\n" * 600
        lines = [
            _call("p1", "cat src/foo.py"),
            _output("p1", content),
            _call("p2", "sed -n '1,20p' src/foo.py | grep -f patterns.txt"),
            _output("p2", content[:200]),
        ]
        sessions = tmp_path / "sessions" / "2026" / "12"
        sessions.mkdir(parents=True)
        (sessions / "rollout-pipe.jsonl").write_text("\n".join(lines))

        r = audit_codex(tmp_path / "sessions")
        assert r.read_calls == 2
        assert r.rereads_same_path == 1
        assert r.distinct_files_read == 1

        m = simulate_codex_maturation(tmp_path / "sessions")
        assert m.read_calls == 2
        assert m.rereads_any == 1
    pytest.main([__file__, "-v"])

    @pytest.mark.parametrize(
        ("command", "expected"),
        [
            # Quoted and unquoted filenames containing embedded hashes
            ("cat docs/issue#123.md", ("read", "/repo/docs/issue#123.md", False)),
            ("cat 'docs/issue#123.md'", ("read", "/repo/docs/issue#123.md", False)),
            ('cat "docs/issue#123.md"', ("read", "/repo/docs/issue#123.md", False)),
            # Escaped leading hashes are literal filename characters, not comments
            (r"cat \#notes.md", ("read", "/repo/#notes.md", False)),
            # Actual POSIX shell comments (unquoted, unescaped # at word start) ignored
            ("cat src/foo.py # trailing comment > fake.txt", ("read", "/repo/src/foo.py", False)),
            # Redirect targets with embedded hashes and trailing comments
            ("echo ok > docs/out#1.md # > fake.txt", ("edit", "/repo/docs/out#1.md", False)),
            ("echo ok >>docs/out#2.md", ("edit", "/repo/docs/out#2.md", False)),
            # Standalone quoted operators before real redirect or read path
            ("echo '>' > docs/example.md", ("edit", "/repo/docs/example.md", False)),
            ("sed -n -e '1,20p' -e ';' src/foo.py", ("read", "/repo/src/foo.py", True)),
            # Pipelines and compound commands
            ("cd /repo && cat docs/issue#123.md", ("read", "/repo/docs/issue#123.md", False)),
            ("printf 'x' | tee docs/out#3.md", ("edit", "/repo/docs/out#3.md", False)),
        ],
    )
    def test_posix_hashes_comments_and_quoted_operators(self, command, expected):
        assert classify_command(command, workdir="/repo") == expected

    def test_quoted_and_unquoted_hash_paths_count_as_reread(self, tmp_path):
        from headroom.audit.maturation import simulate_codex_maturation

        content = "line\n" * 600
        lines = [
            _call("h1", "cat 'docs/issue#123.md'"),
            _output("h1", content),
            _call("h2", "cat docs/issue#123.md"),
            _output("h2", content[:300]),
        ]
        sessions = tmp_path / "sessions" / "2026" / "12"
        sessions.mkdir(parents=True)
        (sessions / "rollout-hash.jsonl").write_text("\n".join(lines))

        r = audit_codex(tmp_path / "sessions")
        assert r.read_calls == 2
        assert r.distinct_files_read == 1
        assert r.rereads_same_path == 1

        m = simulate_codex_maturation(tmp_path / "sessions")
        assert m.read_calls == 2
        assert m.rereads_any == 1


    @pytest.mark.parametrize(
        ("command", "expected"),
        [
            # Descriptor redirections on reads (reviewer regression + variants)
            ("sed -n 1p src/foo.py 2>/dev/null", ("read", "/repo/src/foo.py", True)),
            ("sed -n 1p src/foo.py 2> /dev/null", ("read", "/repo/src/foo.py", True)),
            ("cat src/foo.py 2>&1", ("read", "/repo/src/foo.py", False)),
            ("cat 2>&1 src/foo.py", ("read", "/repo/src/foo.py", False)),
            ("sed -n 1p src/foo.py 2>&1 | grep foo", ("read", "/repo/src/foo.py", True)),
            # Quoted descriptor literal is NOT a redirection
            ("cat src/foo.py '2>/dev/null'", ("read", "/repo/src/foo.py", False)),
            # Genuine descriptor output / append redirects
            ("echo ok 1> docs/out.txt", ("edit", "/repo/docs/out.txt", False)),
            ("echo ok 1>> docs/out.txt", ("edit", "/repo/docs/out.txt", False)),
            ("echo ok 2>> docs/err.log", ("edit", "/repo/docs/err.log", False)),
            # Stdin-redirected reads
            ("head -n 20 < README.md", ("read", "/repo/README.md", True)),
            ("sed -n '1,20p' < src/foo.py | grep -f patterns.txt", ("read", "/repo/src/foo.py", True)),
            # Standalone redirects (no command name)
            ("> docs/out.txt", ("edit", "/repo/docs/out.txt", False)),
            (">> docs/out.txt", ("edit", "/repo/docs/out.txt", False)),
        ],
    )
    def test_descriptor_stdin_and_standalone_redirections(self, command, expected):
        assert classify_command(command, workdir="/repo") == expected

    def test_sed_with_stderr_devnull_preserves_reread_in_audit_and_maturation(self, tmp_path):
        from headroom.audit.maturation import simulate_codex_maturation

        content = "line\n" * 600
        lines = [
            _call("d1", "cat src/foo.py"),
            _output("d1", content),
            _call("d2", "sed -n 1p src/foo.py 2>/dev/null"),
            _output("d2", content[:200]),
        ]
        sessions = tmp_path / "sessions" / "2026" / "12"
        sessions.mkdir(parents=True)
        (sessions / "rollout-fd.jsonl").write_text("\n".join(lines))

        r = audit_codex(tmp_path / "sessions")
        assert r.read_calls == 2
        assert r.distinct_files_read == 1
        assert r.rereads_same_path == 1

        m = simulate_codex_maturation(tmp_path / "sessions")
        assert m.read_calls == 2
        assert m.rereads_any == 1

    @pytest.mark.parametrize(
        ("command", "expected"),
        [
            # Input-only redirect before subsequent command
            ("< README.md && head -n 1 README.md", ("read", "/repo/README.md", True)),
            # Extensionless operand must not fall back to /dev/null or stdin redirect
            ("head -n 1 LICENSE </dev/null", ("read", None, True)),
            ("head -n 1 LICENSE < other.txt", ("read", None, True)),
            # Shell-generated stdin (here-string & process substitution) must not invent file paths
            ("head -n 1 <<< 'sample text'", ("read", None, True)),
            ("cat <(printf hello)", ("read", None, False)),
            # Compound command with real stdin-redirected read
            ("true && head -n 20 < README.md", ("read", "/repo/README.md", True)),
        ],
    )
    def test_input_only_extensionless_and_shell_generated_inputs(self, command, expected):
        assert classify_command(command, workdir="/repo") == expected

    @pytest.mark.parametrize(
        ("command", "expected"),
        [
            # Grouped short options & attached/separate option values with stdin redirect
            ("tail -qn 5 < README.md", ("read", "/repo/README.md", True)),
            ("head -vn 5 < README.md", ("read", "/repo/README.md", True)),
            ("head -vn5 < README.md", ("read", "/repo/README.md", True)),
            ("head --lines=5 < README.md", ("read", "/repo/README.md", True)),
            ("head --lines 5 < README.md", ("read", "/repo/README.md", True)),
            ("head -n 5 -- - < README.md", ("read", "/repo/README.md", True)),
            ("cat - < README.md", ("read", "/repo/README.md", False)),
            # Sed implicit script & explicit -e/-f scripts with stdin redirect vs file operand
            ("sed -n '$p' < README.md", ("read", "/repo/README.md", True)),
            ("sed -n -e '$p' < README.md", ("read", "/repo/README.md", True)),
            ("sed -n -f rules.sed < README.md", ("read", "/repo/README.md", True)),
            ("sed -n '$p' - < README.md", ("read", "/repo/README.md", True)),
            ("sed -n -e '$p' src/foo.py", ("read", "/repo/src/foo.py", True)),
        ],
    )
    def test_grouped_flags_sed_scripts_and_stdin_operands(self, command, expected):
        assert classify_command(command, workdir="/repo") == expected

    def test_grouped_flags_and_sed_stdin_preserve_rereads_end_to_end(self, tmp_path):
        from headroom.audit.maturation import simulate_codex_maturation

        content = "line\n" * 600
        lines = [
            _call("g1", "cat README.md"),
            _output("g1", content),
            _call("g2", "tail -qn 5 < README.md"),
            _output("g2", content[:100]),
            _call("g3", "sed -n '$p' < README.md"),
            _output("g3", content[:50]),
        ]
        sessions = tmp_path / "sessions" / "2026" / "12"
        sessions.mkdir(parents=True)
        (sessions / "rollout-grouped.jsonl").write_text("\n".join(lines))

        r = audit_codex(tmp_path / "sessions")
        assert r.read_calls == 3
        assert r.distinct_files_read == 1
        assert r.rereads_same_path == 2

        m = simulate_codex_maturation(tmp_path / "sessions")
        assert m.read_calls == 3
        assert m.rereads_any == 2

    @pytest.mark.parametrize(
        ("command", "expected"),
        [
            # Left-to-right stdin redirection precedence (simple & compound)
            ("cat < first.py < second.py", ("read", "/repo/second.py", False)),
            ("cat < first.py 0< second.py", ("read", "/repo/second.py", False)),
            ("true && cat < first.py < second.py", ("read", "/repo/second.py", False)),
            # Non-stdin descriptor (fd 3) does not override stdin fd 0
            ("cat < first.py 3< other.py", ("read", "/repo/first.py", False)),
            # Later non-file stdin overrides clear earlier file stdin
            ("cat < first.py </dev/null", ("read", None, False)),
            ("cat < first.py <<< 'override'", ("read", None, False)),
            ("cat < first.py 0<&3", ("read", None, False)),
            # GNU sed reordered options (file operand before -e / -f)
            ("sed README.md -n -e '1p'", ("read", "/repo/README.md", True)),
            ("sed README.md -n -f rules.sed", ("read", "/repo/README.md", True)),
        ],
    )
    def test_stdin_precedence_and_gnu_reordered_sed_options(self, command, expected):
        assert classify_command(command, workdir="/repo") == expected

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
