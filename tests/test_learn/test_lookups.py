"""Lookups repeated across sessions: the rediscovery a repo map prevents.

Failure analysis and loop detection both miss a session re-reading the files
every earlier session also read to find its way around: those calls succeed
and do not repeat within their session. These tests pin that such lookups are
keyed alike however they were made (read tool, ``cat``, ``sed -n``), counted
once per session, kept apart from writes, and shown to the model.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from headroom.learn.analyzer import SessionAnalyzer, _build_digest
from headroom.learn.lookups import (
    detect_repeated_lookups,
    lookup_keys,
    measure_orientation,
)
from headroom.learn.models import ProjectInfo, SessionData, ToolCall

ROOT = Path("/repo")


def _call(name: str, n: int, output: str = "x" * 400, **inp: str) -> ToolCall:
    return ToolCall(
        name=name,
        tool_call_id=f"id{n}",
        input_data=inp,
        output=output,
        is_error=False,
        msg_index=n,
        output_bytes=len(output),
    )


def _session(sid: str, *calls: ToolCall) -> SessionData:
    return SessionData(session_id=sid, tool_calls=list(calls))


def _bash(command: str, n: int = 0) -> list[tuple[str, str]]:
    return lookup_keys(_call("Bash", n, command=command), (ROOT,))


def test_a_file_read_in_three_sessions_is_one_repeated_lookup():
    sessions = [
        _session("s1", _call("Read", 1, file_path="/repo/headroom/proxy/server.py")),
        _session("s2", _call("Bash", 2, command="cat headroom/proxy/server.py")),
        _session("s3", _call("Bash", 3, command="sed -n 1,80p ./headroom/proxy/server.py")),
    ]

    [lookup] = detect_repeated_lookups(sessions, (ROOT,))

    assert (lookup.kind, lookup.target) == ("read", "headroom/proxy/server.py")
    assert (lookup.sessions, lookup.calls, lookup.tokens) == (3, 3, 300)


def test_repeats_inside_one_session_count_as_one_session():
    one = _session("s1", *(_call("Read", n, file_path="a.py") for n in range(3)))
    two = _session("s2", _call("Read", 10, file_path="a.py"))

    assert detect_repeated_lookups([one, two], (ROOT,)) == []

    three = _session("s3", _call("Read", 20, file_path="a.py"))
    [lookup] = detect_repeated_lookups([one, two, three], (ROOT,))
    assert (lookup.sessions, lookup.calls) == (3, 5)


def test_a_replayed_call_does_not_count_as_another_session():
    # A resumed conversation is written as a new transcript replaying the old turns.
    replayed = [_session(f"s{n}", _call("Read", 1, file_path="a.py")) for n in range(3)]

    assert detect_repeated_lookups(replayed, (ROOT,)) == []


def test_writes_and_edits_are_not_lookups():
    assert lookup_keys(_call("Edit", 0, file_path="a.py"), (ROOT,)) == []
    assert _bash("sed -i 's/a/b/' a.py") == []
    assert _bash("grep -n foo a.py > hits.txt") == []
    assert _bash("cat > gen.py <<'EOF'\ncat a.py\nEOF") == []
    # A quoted `<<EOF` is a pattern, not a heredoc: the next line is still a command.
    assert _bash("rg '<<EOF' src\ncat README.md") == [
        ("search", '"<<EOF" in src'),
        ("read", "README.md"),
    ]
    # A quote spanning lines keeps its `<<EOF` a pattern on every line it spans.
    assert _bash("rg 'first\n<<EOF\nlast' src\ncat README.md") == [
        ("search", '"first\n<<EOF\nlast" in src'),
        ("read", "README.md"),
    ]


def test_shell_searches_and_listings_are_keyed():
    assert _bash('grep -rn "def \\|class " headroom/proxy 2>/dev/null | head -20') == [
        ("search", '"def \\|class " in headroom/proxy')
    ]
    assert _bash("rg -n create_app") == [("search", '"create_app" in .')]
    assert _bash("ls tests/ && find tests -name '*.py'") == [
        ("list", "tests"),
        ("list", '"*.py" in tests'),
    ]
    assert _bash("tree -L 2 headroom") == [("list", "headroom")]
    assert _bash("grep --context 3 foo a.py") == [("search", '"foo" in a.py')]
    assert _bash("rg -r bar foo src") == [("search", '"foo" in src')]
    assert _bash("head -n 50 a.py; X=1 tail -f /repo/b.log") == [
        ("read", "a.py"),
        ("read", "b.log"),
    ]


def test_angle_brackets_in_a_quoted_pattern_are_not_redirections():
    assert _bash('grep -rn "<div" templates') == [("search", '"<div" in templates')]
    assert _bash('rg "Option<String>" src') == [("search", '"Option<String>" in src')]
    assert _bash("grep 'x > 0' a.py") == [("search", '"x > 0" in a.py')]
    assert _bash("cat a.py 2>&1 | head") == [("read", "a.py")]
    assert _bash("cat a.py >> out.txt") == []


def test_relative_paths_follow_a_cd_earlier_in_the_command():
    assert _bash("cd headroom/learn && sed -n 1,40p lookups.py") == [
        ("read", "headroom/learn/lookups.py")
    ]
    assert _bash("cd /repo/tests; ls") == [("list", "tests")]
    # Out of the project, or somewhere only the shell knows: not a map entry.
    assert _bash("cd .. && cat a.py") == []
    assert _bash('cd "$d" && cat a.py && cat /repo/b.py') == [("read", "b.py")]


def test_a_worktree_inside_the_repo_keys_its_files_as_the_repos():
    roots = (ROOT, ROOT / ".claude/worktrees/w")
    read = _call("Read", 0, file_path="/repo/.claude/worktrees/w/a.py")

    assert lookup_keys(read, roots) == [("read", "a.py")]


def test_a_worktree_file_read_by_either_spelling_counts_as_one_lookup():
    roots = (ROOT, ROOT / ".claude/worktrees/w")
    sessions = [
        _session("s1", _call("Bash", 1, command="cat .claude/worktrees/w/a.py")),
        _session("s2", _call("Read", 2, file_path="/repo/.claude/worktrees/w/a.py")),
        _session("s3", _call("Bash", 3, command="cd .claude/worktrees && cat w/a.py")),
    ]

    [lookup] = detect_repeated_lookups(sessions, roots)
    assert (lookup.target, lookup.sessions) == ("a.py", 3)


def test_a_session_and_its_subagents_count_as_one_session():
    def transcript(sid: str, n: int, parent: str = "") -> SessionData:
        session = _session(sid, _call("Read", n, file_path="a.py"))
        session.parent_session_id = parent
        return session

    one_conversation = [
        transcript("s1", 1),
        transcript("agent-a", 2, "s1"),
        transcript("agent-b", 3, "s1"),
    ]
    assert detect_repeated_lookups(one_conversation, (ROOT,)) == []

    [lookup] = detect_repeated_lookups(
        [*one_conversation, transcript("s2", 4), transcript("agent-c", 5, "s3")], (ROOT,)
    )
    assert (lookup.sessions, lookup.calls) == (3, 5)


def test_paths_outside_the_project_are_not_map_entries():
    assert lookup_keys(_call("Read", 0, file_path="/work/shared/style.md"), (ROOT,)) == []
    assert _bash("cat /work/shared/style.md ~/notes.md /repo/a.py") == [("read", "a.py")]


def test_a_windows_read_shares_its_key_with_a_relative_one():
    roots = (Path("C:/repo"),)
    read = _call("Read", 0, file_path="C:\\repo\\src\\app.py")
    cat = _call("Bash", 1, command="cat src/app.py")

    assert lookup_keys(read, roots) == lookup_keys(cat, roots) == [("read", "src/app.py")]


def test_rg_files_is_a_listing():
    assert _bash("rg --files") == [("list", ".")]
    assert _bash("rg --files src tests") == [("list", "src"), ("list", "tests")]
    assert _bash("rg --files --sort path") == [("list", ".")]


def test_windows_paths_compare_without_case_and_a_drive_root_is_outside():
    roots = (Path("C:/repo"),)
    read = _call("Read", 0, file_path="c:\\Repo\\src\\app.py")

    assert lookup_keys(read, roots) == [("read", "src/app.py")]
    assert lookup_keys(_call("Read", 1, file_path="C:\\notes.md"), roots) == []

    def ran_in(cwd: str, n: int) -> SessionData:
        session = _session(f"s{n}", _call("Bash", n, command="cat README.md"))
        session.cwd = cwd
        return session

    assert detect_repeated_lookups([ran_in("C:\\", n) for n in range(3)], roots) == []
    [lookup] = detect_repeated_lookups([ran_in("c:\\REPO", n) for n in range(3)], roots)
    assert (lookup.target, lookup.sessions) == ("README.md", 3)


def test_cd_up_from_a_windows_directory_keeps_its_drive():
    roots = (Path("C:/repo"),)

    def keys(command: str, cwd: str) -> list[tuple[str, str]]:
        return lookup_keys(_call("Bash", 0, command=command), roots, cwd)

    assert keys("cd ..; cat README.md", "C:\\repo\\src\\pkg") == [("read", "src/README.md")]
    assert keys("cd ..; ls", "C:\\repo") == []  # lists the drive root, not the repo


def test_cd_up_from_a_unc_share_keeps_the_share():
    roots = (Path("//server/share/repo"),)

    def keys(command: str, cwd: str) -> list[tuple[str, str]]:
        return lookup_keys(_call("Bash", 0, command=command), roots, cwd)

    cwd = "\\\\server\\share\\repo\\src\\pkg"
    assert keys("cd ..; cat README.md", cwd) == [("read", "src/README.md")]
    assert keys("cd ../../..; ls", cwd) == []  # the share root is outside the repo


_DRIVE = "C:\\repo\\src\\pkg"
_UNC = "\\\\server\\share\\repo\\src\\pkg"


@pytest.mark.parametrize(
    ("cwd", "command", "expected"),
    [
        # A drive session stays a drive session after each cd.
        (_DRIVE, "cd ..; cd '..\\docs'; cat README.md", ["docs/README.md"]),
        (_DRIVE, "cd ..; cd ../../../repo; cat README.md", ["README.md"]),
        (_DRIVE, "cd ..; cd ..; cd ..; cd ..; ls", []),  # clamped at C:\, outside
        (_DRIVE, "cd ..; cd 'D:\\repo'; cat a.py", []),  # another drive
        (_DRIVE, "cd ..; cd 'D:\\x'; cd 'C:\\repo\\docs'; cat a.md", ["docs/a.md"]),
        (_DRIVE, "cd ..; cd '\\repo\\docs'; cat a.md", ["docs/a.md"]),  # root of C:
        ("C:/repo", "cd 'src\\pkg'; cd ../lib; cat a.py", ["src/lib/a.py"]),
        # A UNC session keeps its share, whichever way its slashes lean.
        (_UNC, "cd ..; cd '..\\docs'; cat README.md", ["docs/README.md"]),
        (_UNC, "cd ..; cd ../../../repo; cat README.md", ["README.md"]),
        (_UNC, "cd ..; cd ..; cd ..; cd ..; ls", []),  # clamped at the share, outside
        (_UNC, 'cd "..\\..\\.."; cd repo/docs; cat a.md', ["docs/a.md"]),
        (_UNC, "cd ..; cd //server/share/repo/docs; cat a.md", ["docs/a.md"]),
        (_UNC, "cd ..; cd '\\\\other\\share\\repo'; cat a.md", []),
    ],
)
def test_chained_cds_keep_a_windows_session_anchored(
    cwd: str, command: str, expected: list[str]
) -> None:
    roots = (Path("C:/repo"), Path("//server/share/repo"))
    keys = lookup_keys(_call("Bash", 0, command=command), roots, cwd)
    assert [target for _, target in keys] == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("cd ..; cd docs; cat a.md", ["docs/a.md"]),
        ("cd ../..; cd repo/docs; cat a.md", ["docs/a.md"]),
        ("cd ..; cd ../..; ls", []),
        ("cd '..\\docs'; cat a.md", ["src/..\\docs/a.md"]),  # a backslash is a name char
        ("cd //repo/docs; cat a.md", []),
    ],
)
def test_chained_cds_in_a_posix_session_are_unchanged(command: str, expected: list[str]) -> None:
    keys = lookup_keys(_call("Bash", 0, command=command), (ROOT,), "/repo/src")
    assert [target for _, target in keys] == expected


def test_a_posix_directory_starting_with_two_slashes_is_not_a_share():
    # `//repo/src` on Linux is a POSIX path: `cd ..` goes up to `//repo`.
    keys = lookup_keys(
        _call("Bash", 0, command="cd ..; cat README.md"), (Path("//repo"),), "//repo/src"
    )
    assert keys == [("read", "README.md")]


def test_a_codex_call_runs_in_its_own_workdir():
    # The rollout says the session started in /repo/sub; this call ran in /repo.
    call = _call("Bash", 0, command="cat README.md", workdir="/repo")
    assert lookup_keys(call, (ROOT,), "sub") == [("read", "README.md")]
    assert lookup_keys(_call("Bash", 1, command="cat a.py", workdir="lib"), (ROOT,), "sub") == [
        ("read", "sub/lib/a.py")
    ]
    assert lookup_keys(_call("Bash", 2, command="cat a.py", workdir="/elsewhere"), (ROOT,)) == []


def test_sessions_that_ran_outside_the_project_do_not_count():
    # Codex pools every repository's rollouts into one project; each knows its cwd.
    def ran_in(cwd: str, n: int, command: str) -> SessionData:
        session = _session(f"s{n}", _call("Bash", n, command=command))
        session.cwd = cwd
        return session

    elsewhere = [ran_in(f"/work/app{n}", n, "cat README.md") for n in range(3)]
    assert detect_repeated_lookups(elsewhere, (ROOT,)) == []

    in_sub = [ran_in("/repo/sub", 10 + n, "cat a.py") for n in range(3)]
    [lookup] = detect_repeated_lookups([*elsewhere, *in_sub], (ROOT,))
    assert (lookup.target, lookup.sessions) == ("sub/a.py", 3)


def test_a_codex_rollout_that_never_names_its_checkout_feeds_no_relative_reads():
    # Without a cwd in session_meta or a workdir, `cat README.md` could be any repo's.
    def unknown(n: int, **inp: str) -> SessionData:
        session = _session(f"s{n}", _call("Bash", n, **inp))
        session.cwd = None
        return session

    assert (
        detect_repeated_lookups([unknown(n, command="cat README.md") for n in range(3)], (ROOT,))
        == []
    )
    edited = _session("e", _call("Read", 20, file_path="a.py"), _call("Edit", 21, file_path="a.py"))
    edited.cwd = None
    assert measure_orientation([edited], (ROOT,)) is None
    # A workdir is checkout evidence.
    named = [unknown(10 + n, command="cat README.md", workdir="/repo") for n in range(3)]
    [lookup] = detect_repeated_lookups(named, (ROOT,))
    assert (lookup.target, lookup.sessions) == ("README.md", 3)


def test_scratch_files_and_shell_variables_are_not_project_lookups():
    sessions = [
        _session(f"s{n}", _call("Bash", n, command='cat /tmp/out.txt "$f"')) for n in range(3)
    ]

    assert detect_repeated_lookups(sessions, (ROOT,)) == []
    assert _bash('grep -n "$name" a.py') == []
    # A regex anchor is not a shell variable.
    assert _bash("grep -n 'return$' a.py") == [("search", '"return$" in a.py')]


def test_orientation_is_what_sessions_spend_before_their_first_edit():
    def editing(sid: str, reads: int) -> SessionData:
        calls = [_call("Read", n, output="x" * 100, file_path=f"f{n}.py") for n in range(reads)]
        calls.append(_call("Edit", 99, output="x" * 100, file_path="a.py"))
        return _session(sid, *calls)

    reading_only = _session("s3", _call("Read", 0, file_path="a.py"))
    orientation = measure_orientation([editing("s1", 2), editing("s2", 4), reading_only])

    assert orientation is not None
    assert (orientation.sessions, orientation.median_calls) == (2, 3)
    assert orientation.token_share == 6 / 8


def test_digest_lists_repeated_lookups_with_line_counts_measured_on_disk(tmp_path: Path):
    (tmp_path / "big.py").write_text("line\n" * 1200)
    project = ProjectInfo(name="p", project_path=tmp_path, data_path=tmp_path)
    sessions = [
        _session(f"s{n}", _call("Read", n, file_path=str(tmp_path / "big.py"))) for n in range(3)
    ]

    digest = _build_digest(project, sessions)

    assert "=== Repeated Lookups Across Sessions ===" in digest
    assert "- read big.py (1,200 lines): 3 sessions, 3 calls, ~300 tokens" in digest


def test_lookups_never_crowd_the_sessions_out_of_the_digest(tmp_path: Path):
    project = ProjectInfo(name="p", project_path=tmp_path, data_path=tmp_path)
    sessions = [
        _session(f"s{k}", *(_call("Read", k * 1000 + n, file_path=f"m{n}.py") for n in range(300)))
        for k in range(3)
    ]
    prior = "=== Prior Learned Patterns ===\n" + "- kept bullet\n" * 300

    with patch("headroom.learn.analyzer._build_prior_patterns_section", return_value=prior):
        digest = _build_digest(project, sessions, max_tokens=3_000)

    assert "=== Repeated Lookups Across Sessions ===" in digest
    assert "=== Session s0" in digest
    assert len(digest) <= 3_000 * 4


@patch("headroom.learn.analyzer._call_llm")
def test_repeated_lookups_alone_are_reason_to_analyze(mock_call_llm: MagicMock, tmp_path: Path):
    # No failures, no loops, no events: before, analyze() returned without asking the model.
    mock_call_llm.return_value = {"context_file_rules": [], "memory_file_rules": []}
    project = ProjectInfo(name="p", project_path=tmp_path, data_path=tmp_path)
    sessions = [_session(f"s{n}", _call("Read", n, file_path="a.py")) for n in range(3)]

    SessionAnalyzer(model="test-model").analyze(project, sessions)

    mock_call_llm.assert_called_once()
    assert "read a.py: 3 sessions" in mock_call_llm.call_args[0][0]


def _codex_windows(command: str, n: int = 0) -> ToolCall:
    # Codex on Windows records each call's directory and runs it in PowerShell.
    return _call("Bash", n, command=command, workdir="C:\\repo")


@pytest.mark.parametrize(
    "command",
    [
        "cat src\\app.py",
        "cat C:\\repo\\src\\app.py",
        "Get-Content src\\app.py",
        "Get-Content -Path 'src\\app.py' -TotalCount 50",
        "gc -LiteralPath:src\\app.py -Raw",
        "type src/app.py",
        "cd src; Get-Content app.py",
        "Get-Content src\\app.py | Select-Object -First 5",
    ],
)
def test_a_powershell_read_keys_like_any_other_read_of_the_file(command: str) -> None:
    roots = (Path("C:/repo"),)
    assert lookup_keys(_codex_windows(command), roots) == [("read", "src/app.py")]


def test_powershell_keeps_backslashes_in_search_patterns_and_paths():
    roots = (Path("C:/repo"),)
    keys = lookup_keys(_codex_windows('rg -n "foo\\(" src\\services'), roots)
    assert keys == [("search", '"foo\\(" in src/services')]
    # A redirected Get-Content writes a file; it is not a lookup.
    assert lookup_keys(_codex_windows("Get-Content src\\app.py > out.txt"), roots) == []


def test_three_sessions_reading_one_file_through_powershell_are_one_repeated_lookup():
    roots = (Path("C:/repo"),)
    sessions = [
        _session("s1", _codex_windows("Get-Content src\\app.py", 1)),
        _session("s2", _codex_windows("cat src/app.py", 2)),
        _session("s3", _codex_windows("Get-Content -Path C:\\repo\\src\\app.py -TotalCount 80", 3)),
    ]

    [lookup] = detect_repeated_lookups(sessions, roots)

    assert (lookup.kind, lookup.target, lookup.sessions) == ("read", "src/app.py", 3)


def test_posix_codex_calls_keep_posix_rules():
    # `type` is a shell builtin, not a read, and `\|` stays a grep alternation.
    keys = lookup_keys(_call("Bash", 0, command="type src/app.py", workdir="/repo"), (ROOT,))
    assert keys == []
    grep = _call("Bash", 1, command="grep -n 'a\\|b' src/app.py", workdir="/repo")
    assert lookup_keys(grep, (ROOT,)) == [("search", '"a\\|b" in src/app.py')]


def test_a_powershell_path_array_is_one_read_per_file():
    command = "Get-Content -Path src\\app.py,src\\util.py -TotalCount 5"

    assert lookup_keys(_codex_windows(command), (Path("C:/repo"),)) == [
        ("read", "src/app.py"),
        ("read", "src/util.py"),
    ]


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        # The backtick escapes `;` in PowerShell, so the file is `a;b.txt`.
        ("Get-Content a`;b.txt", [("read", "a;b.txt")]),
        ("Get-Content 'a;b.txt'", [("read", "a;b.txt")]),
        # Unescaped, `;` ends the statement: `Get-Content a`, then `b.txt`.
        ("Get-Content a;b.txt", [("read", "a")]),
        ("Get-Content -ErrorAction Stop a.txt; gc b.txt", [("read", "a.txt"), ("read", "b.txt")]),
    ],
)
def test_powershell_escaped_semicolon_stays_in_the_filename(command, expected):
    assert lookup_keys(_codex_windows(command), (Path("C:/repo"),)) == expected


def test_posix_backslash_still_escapes_a_semicolon():
    tc = _call("Bash", 0, command="cat a\\;b.txt; grep -n 'x' c.py")
    assert lookup_keys(tc, (ROOT,)) == [("read", "a;b.txt"), ("search", '"x" in c.py')]


def test_a_quoted_comma_is_part_of_one_powershell_filename():
    command = "Get-Content -LiteralPath 'report,final.txt'"

    assert lookup_keys(_codex_windows(command), (Path("C:/repo"),)) == [
        ("read", "report,final.txt")
    ]


@pytest.mark.parametrize("command", ["Get-Content \\README.md", "cd src; gc \\README.md"])
def test_a_drive_rooted_powershell_path_is_not_the_repos_file(command):
    # From C:\repo, `\README.md` is C:\README.md, outside the project.
    assert lookup_keys(_codex_windows(command), (Path("C:/repo"),)) == []


def test_a_powershell_read_sent_to_a_file_is_not_a_lookup():
    assert (
        lookup_keys(_codex_windows("Get-Content src\\app.py > out.txt"), (Path("C:/repo"),)) == []
    )


@pytest.mark.parametrize(
    "command",
    [
        "Get-Content src\\app.py `\r\n  -Tail 5\r\ngc src\\util.py",
        "Get-Content src\\app.py,\r\n  src\\util.py",
        "Get-Content src\\app.py |\r\n  Select-Object -First 3\r\ngc src\\util.py",
    ],
    ids=["backtick-crlf", "array-crlf", "pipe-crlf"],
)
def test_powershell_line_continuations(command):
    assert lookup_keys(_codex_windows(command), (Path("C:/repo"),)) == [
        ("read", "src/app.py"),
        ("read", "src/util.py"),
    ]


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        # A native program gets the comma as text: the next line is its own command.
        ("rg TODO,\nGet-Content src/app.py", [("search", '"TODO," in .'), ("read", "src/app.py")]),
        # So is an escaped comma in a filename.
        ("gc a`,\r\ngc src/app.py -Tail 5", [("read", "a,"), ("read", "src/app.py")]),
    ],
    ids=["native-argument", "escaped-comma"],
)
def test_a_literal_comma_does_not_swallow_the_next_line(command, expected):
    assert lookup_keys(_codex_windows(command), (Path("C:/repo"),)) == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        # Both globs belong to -Include: neither is a file key.
        ("gc -Include *.py, *.txt -Path src\\*", [("read", "src/*")]),
        ("gc -Exclude *.md, *.txt src\\app.py", [("read", "src/app.py")]),
        # A spaced -Path array is two files.
        (
            "gc -Path src\\app.py, src\\util.py -Tail 5",
            [("read", "src/app.py"), ("read", "src/util.py")],
        ),
    ],
    ids=["include-array", "exclude-array", "path-array"],
)
def test_a_spaced_powershell_array_belongs_to_its_parameter(command, expected):
    assert lookup_keys(_codex_windows(command), (Path("C:/repo"),)) == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("Get-Content '-draft.txt', 'notes.txt'", [("read", "-draft.txt"), ("read", "notes.txt")]),
        ("Get-Content `-draft.txt", [("read", "-draft.txt")]),
    ],
    ids=["quoted-array", "escaped-dash"],
)
def test_a_quoted_dash_names_a_powershell_file(command, expected):
    assert lookup_keys(_codex_windows(command), (Path("C:/repo"),)) == expected
