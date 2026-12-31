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


WIN = "C:\\repo"


class TestWindowsPowerShell:
    """A Windows workdir means Codex ran the command in PowerShell (#5444)."""

    @pytest.mark.parametrize(
        ("cmd", "partial"),
        [
            ("cat src\\app.py", False),
            ("cat C:\\repo\\src\\app.py", False),
            ("cat src/app.py", False),
            ("Get-Content src\\app.py", False),
            ("get-content src\\app.py -Raw", False),
            ("gc src\\app.py", False),
            ("type src\\app.py", False),
            ("Get-Content -Path 'src\\app.py' -TotalCount 50", True),
            ("Get-Content src\\app.py -Tail:20", True),
        ],
    )
    def test_reads_of_one_file_share_one_path(self, cmd, partial):
        assert classify_command(cmd, WIN) == ("read", "C:\\repo\\src\\app.py", partial)

    @pytest.mark.parametrize(
        ("cmd", "path"),
        [
            ("Get-Content -LiteralPath:README.md", "C:\\repo\\README.md"),
            ("Get-Content LICENSE", "C:\\repo\\LICENSE"),
            ("Get-Content -Filter *.py -Path src\\app.py", "C:\\repo\\src\\app.py"),
            ("Get-Content src\\app.py,src\\util.py", "C:\\repo\\src\\app.py"),
            ("Get-Content 'report,final.txt'", "C:\\repo\\report,final.txt"),
            ("Get-Content a`;b.txt", "C:\\repo\\a;b.txt"),
            # An unescaped `;` ends the statement: the first read decides.
            ("Get-Content src\\app.py; gc src\\util.py", "C:\\repo\\src\\app.py"),
            ("Get-Content src/app.py; gc src/util.py", "C:\\repo\\src\\app.py"),
            ("Get-Content -ErrorAction Stop notes.txt", "C:\\repo\\notes.txt"),
            # A spaced array belongs to its parameter as a whole.
            ("gc -Include *.py, *.txt -Path .\\*", "C:\\repo\\*"),
            ("gc -Include *.py , *.txt -Path .\\*", "C:\\repo\\*"),
            ("gc -Exclude *.md, *.txt src\\app.py", "C:\\repo\\src\\app.py"),
            # A quoted leading dash is a filename, not a parameter.
            ("Get-Content '-draft.txt', 'notes.txt'", "C:\\repo\\-draft.txt"),
            ("Get-Content `-draft.txt", "C:\\repo\\-draft.txt"),
            ("gc -ea:SilentlyContinue -OutVariable out notes.txt", "C:\\repo\\notes.txt"),
            ("Get-Content \\README.md", "C:\\README.md"),
        ],
    )
    def test_get_content_paths_come_from_its_parameters(self, cmd, path):
        assert classify_command(cmd, WIN)[:2] == ("read", path)

    @pytest.mark.parametrize("cmd", [";", " ; ;", "\n"])
    def test_separator_only_command_is_other(self, cmd):
        assert classify_command(cmd, WIN) == ("other", None, False)

    @pytest.mark.parametrize(
        "cmd",
        [
            "Get-Content src\\app.py |\nSelect-Object -First 10",
            "Get-Content src\\app.py |\r\n  Select-Object -First 10",
            "Get-Content src\\app.py `\n  -Tail 5",
            "Get-Content src\\app.py `\r\n  -Tail 5",
        ],
        ids=["pipe-lf", "pipe-crlf", "backtick-lf", "backtick-crlf"],
    )
    def test_a_limit_on_a_continued_line_is_a_partial_read(self, cmd):
        assert classify_command(cmd, WIN) == ("read", "C:\\repo\\src\\app.py", True)

    @pytest.mark.parametrize(
        ("cmd", "expected"),
        [
            ("gc a`,\ngc src\\util.py -Tail 5", ("read", "C:\\repo\\a,", False)),
            ("rg TODO,\nGet-Content src\\app.py", ("search", None, False)),
            (
                "Get-Content src\\app.py,\n  src\\util.py -Tail 5",
                ("read", "C:\\repo\\src\\app.py", True),
            ),
        ],
        ids=["escaped-comma", "native-argument", "array-continues"],
    )
    def test_only_an_array_comma_continues_the_line(self, cmd, expected):
        assert classify_command(cmd, WIN) == expected

    def test_quoted_path_with_spaces(self):
        _, path, _ = classify_command('Get-Content "src\\my file.py"', WIN)
        assert path == "C:\\repo\\src\\my file.py"

    @pytest.mark.parametrize(
        ("cmd", "category"),
        [
            ("Select-String -Path src\\*.py -Pattern retry", "search"),
            ("sls retry src\\app.py", "search"),
            ("rg -n retry src\\services", "search"),
            ("C:\\Git\\cmd\\git.exe status", "git"),
            ("npm.cmd test", "build/test"),
        ],
    )
    def test_powershell_program_names(self, cmd, category):
        assert classify_command(cmd, WIN)[0] == category

    def test_posix_workdir_keeps_posix_rules(self):
        # `type` is a shell builtin there, and a backslash is an escape.
        assert classify_command("type src/app.py", "/repo")[0] == "other"
        assert classify_command("cat src\\ app.py", "/repo")[1] == "/repo/src app.py"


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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_windows_rereads_of_one_file_count_however_it_is_spelled(tmp_path):
    content = "line\n" * 600
    lines = [
        _call("c1", "Get-Content src\\foo.py", workdir=WIN),
        _output("c1", content),
        _call("c2", "cat src/foo.py", workdir=WIN),
        _output("c2", content),
        _call("c3", "Get-Content -Path C:\\repo\\src\\foo.py -TotalCount 40", workdir=WIN),
        _output("c3", content[:200]),
    ]
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    (sessions / "rollout.jsonl").write_text("\n".join(lines))

    r = audit_codex(sessions)

    assert (r.read_calls, r.reads_partial, r.rereads_same_path) == (3, 1, 2)
    assert r.distinct_files_read == 1
    assert r.top_reread_files == [("foo.py", 3)]


def test_a_separator_only_windows_call_does_not_abort_the_audit(tmp_path):
    lines = [
        _call("c1", ";", workdir=WIN),
        _output("c1", "x"),
        _call("c2", "Get-Content src\\foo.py", workdir=WIN),
        _output("c2", "line\n" * 10),
    ]
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    (sessions / "rollout.jsonl").write_text("\n".join(lines))

    r = audit_codex(sessions)

    assert (r.sessions, r.exec_calls, r.read_calls) == (1, 2, 1)
