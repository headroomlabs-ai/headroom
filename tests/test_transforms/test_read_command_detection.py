"""Tests for `_is_read_command` — which shell commands count as file reads.

Read detection drives read protection: a command classified as a file read has
its output passed verbatim instead of lossy-compressed, because the agent needs
exact bytes to build a patch from. Chained commands used to fall through: only
the first program was inspected, so `wc -l a.py && sed -n '1,60p' a.py` was
classified as a `wc` run and the file content was word-dropped by Kompress.
"""

import json

import pytest

from headroom.tokenizers.estimator import EstimatingTokenCounter
from headroom.transforms.content_router import (
    ContentRouter,
    ContentRouterConfig,
    _command_numbers_lines,
    _is_read_command,
    _join_shell_line_continuations,
    _read_output_should_be_protected,
    _tool_call_command_text,
)


@pytest.mark.parametrize(
    "command",
    [
        "cat foo.py",
        "head -80 foo.py",
        "tail -n 50 foo.py",
        "sed -n '1,60p' foo.py",
        "sed -ne '1,60p' foo.py",
        "sed -En '1,60p' foo.py",
        "sed --quiet '1,60p' foo.py",
        "sed --silent '1,60p' foo.py",
        "sed --quiet --expression='1,60p' foo.py",
        "timeout 30 sed -ne '1,60p' foo.py",
        "sed -n --follow-symlinks '1,60p' foo.py",
        "sed -a -n '1,60p' foo.py",  # BSD sed.
        "sed -n -e '1,60p' foo.py -l",  # BSD line buffering (no argument).
        "sed -l -n '1,60p' foo.py",
        "sed -ln '1,60p' foo.py",
        "sed -l 80 -n '1,60p' foo.py",  # GNU line length takes an argument.
        "sed -nl80 '1,60p' foo.py",
        "cd /repo && cat foo.py",
        "sudo cat foo.py",
        "rtk cat foo.py",
        "git show HEAD:src/foo.py",
        "git --no-pager show HEAD:src/foo.py | cat -n",
        "git show 'release:src/file name.py'",
        "git show --no-color HEAD:src/foo.py",
        "git show HEAD:src/foo.py --",
        "git show :0:src/foo.py",
        "git show 'main@{12:00}:src/foo.py'",
        'bash -lc "cat foo.py"',
        # The `-c` argument is not the first token after the shell.
        'bash --norc -lc "cat foo.py"',
    ],
)
def test_simple_reads_are_detected(command: str) -> None:
    assert _is_read_command(command) is True


@pytest.mark.parametrize(
    "command",
    [
        # The reported case: a read batched behind an unrelated first program.
        "wc -l a.py b.py && sed -n '1,60p' c.py",
        "grep -n X foo.py | head -40; head -80 bar.py",
        "ls -la || cat foo.py",
        "echo start; cat foo.py",
        # Bare `sed` is a stream edit, but the `cat` segment is still a read.
        "sed 's/a/b/' foo.py && cat -n bar.py",
        # A read in the first segment survives a non-read tail.
        "cat foo.py && pytest -q",
        # Trailing and doubled separators produce empty segments, which are skipped.
        "cat foo.py;",
        "ls -la; ; cat foo.py",
        # A write in a SIBLING segment does not unprotect the read segment: the
        # output still carries the exact bytes of foo.py.
        "cat foo.py && echo done > marker",
        "echo done > marker && cat foo.py",
        "sed -n '1,60p' foo.py; touch out >> log",
    ],
)
def test_chained_reads_are_detected(command: str) -> None:
    assert _is_read_command(command) is True


@pytest.mark.parametrize(
    "command",
    [
        # Derived output — stays compressible.
        "grep -n x foo.py",
        "pytest -q",
        "ls -la",
        # A pipeline stage consumes the previous stage's output, not a file:
        # `head` here truncates grep output, it does not read bar.py.
        "grep -n x foo.py | head -40",
        "grep -n x foo.py |\ncat",
        "printf 'derived output\\n' | # explanation\ncat",
        "printf 'derived output\\n' |& # explanation\ncat",
        # Writes are never reads.
        "cat > foo.py",
        # The write lives in the read segment itself — a pipeline is one segment,
        # so `tee` is still visible after the split.
        "cat foo.py | tee bar.py",
        "cat foo.py > copy.py && echo done",
        "sed -n '1,60p' foo.py >> out.txt",
        "sed 's/a/b/' foo.py",
        "sed -n1,60p foo.py",  # Invalid: a script cannot be attached to -n.
        "sed -ni '1,60p' foo.py",
        "sed -n -i '1,60p' foo.py",
        "sed -n -I .bak '1,60p' foo.py",  # BSD in-place editing.
        "sed -n -I '' '1,60p' foo.py",
        "sed -n -l -i '' '1,60p' foo.py",  # BSD -l must not hide in-place flags.
        "sed -n -l -I .bak '1,60p' foo.py",
        "sed -in '1,60p' foo.py",
        "sed --quiet --in-place '1,60p' foo.py",
        "sed --quiet --in-place=.bak '1,60p' foo.py",
        "sed -e 's/a/ -n /' foo.py",  # Script text is not a quiet option.
        "sed -e ' -n ' foo.py",
        "sed -- -n foo.py",  # Option parsing ends at --.
        # Lockfiles are regenerated, never byte-patched.
        "cat uv.lock",
        "git show HEAD:uv.lock",
        "git show :0:uv.lock",
        "git show 'main@{12:00}:uv.lock'",
        "git show HEAD -- src/foo.py",  # A patch, not the file's contents.
        "git show HEAD:src/foo.py -- src/bar.py",
        "git show HEAD:src/foo.py > copy.py",
        # `-n` from a sibling segment must not qualify a bare `sed`.
        "sed 's/a/b/' foo.py && ls -n",
        # A segment that is only an env assignment resolves to no program.
        "FOO=1",
        # A shell invocation with no `-c` argument runs a script, not a read.
        "bash --norc",
        "bash script.sh",
    ],
)
def test_non_reads_are_not_detected(command: str) -> None:
    assert _is_read_command(command) is False


@pytest.mark.parametrize(
    "command",
    [
        "git show HEAD:src/foo.py\nwc -l src/foo.py",
        "wc -l src/foo.py\ngit show HEAD:src/foo.py",
        'bash -lc "git show HEAD:src/foo.py\nprintf done"',
        'bash -lc "printf start\ngit show HEAD:src/foo.py"',
        "git show HEAD:src/foo.py |\ncat -n",
        "git show HEAD:src/foo.py | # line numbers\ncat -n",
    ],
)
def test_git_reads_in_multiline_commands_are_detected(command: str) -> None:
    assert _is_read_command(command) is True


@pytest.mark.parametrize("script", ["cat README.md", "git show HEAD:README.md"])
def test_shell_wrapper_reads_after_line_continuation(script: str) -> None:
    command = f'bash \\\n-lc "{script}"'
    assert _is_read_command(command) is True


def test_shell_wrapper_line_continuation_joins_option_characters() -> None:
    command = 'bash -l\\\nc "git show HEAD:README.md"'
    assert _is_read_command(command) is True


@pytest.mark.parametrize(
    "command",
    [
        "git show \\\n  --no-color HEAD:README.md",
        'bash\\\n  -c "git show HEAD:README.md"',
    ],
)
def test_line_continuations_before_read_options(command: str) -> None:
    assert _is_read_command(command) is True


@pytest.mark.parametrize(
    ("command", "protected"),
    [
        ("""bash -lc 'cat "$1"' _ uv.lock""", False),
        ("""bash -lc 'cat "$1"' _ uv.lock # dependency lock""", False),
        ("""env FOO=1 bash -lc 'cat "$1"' _ uv.lock""", False),
        ("""timeout 2 env FOO=1 bash -lc 'cat "$1"' _ uv.lock""", False),
        ('''bash -lc 'cat -- "${2}"' _ notes.txt "deps/poetry.lock"''', False),
        ("""bash -lc 'cat "$1"' _ README.md uv.lock""", True),
        ("""bash -lc 'cat "$1" README.md' _ uv.lock""", True),
        ("""bash -lc "cat '\\$1'" _ uv.lock""", True),
        ("""bash -lc 'cat "$2"' _ $MAYBE_PATH uv.lock README.md""", True),
        ("""bash -lc 'cat "$2"' _ *.py uv.lock""", True),
        ('bash -lc "cat \\"$1\\"" _ uv.lock', True),
        ("""bash helper.sh bash -lc 'cat "$1"' _ uv.lock""", True),
        ("""xargs -Iuv.lock -afiles.txt bash -lc 'cat "$1"' _ uv.lock""", True),
    ],
)
def test_shell_positional_file_read(command: str, protected: bool) -> None:
    assert _is_read_command(command) is protected


def test_double_quoted_shell_script_line_continuation_joins_path() -> None:
    command = 'bash -lc "git show HEAD:READ\\\nME.md"'
    assert _is_read_command(command, git_tree_operand="HEAD:README.md") is True


@pytest.mark.parametrize("command", ["'literal \\\n newline'", "escaped \\\\\n newline"])
def test_shell_line_continuation_preserves_literal_pairs(command: str) -> None:
    assert _join_shell_line_continuations(command) == command


@pytest.mark.parametrize("command", ["git show HEAD:src", "git show HEAD:src\n# List paths"])
def test_git_tree_listing_is_not_protected(command: str) -> None:
    assert not _read_output_should_be_protected(
        "tree HEAD:src\n\napp.py\nmodels/\n", command=command
    )


def test_git_tree_listing_inside_codex_command_output_is_not_protected() -> None:
    output = (
        "Chunk ID: af81b2\nWall time: 0.20 seconds\nProcess exited with code 0\n"
        "Original token count: 19\nOutput:\ntree HEAD:src\n\nmain.py\nutils/\n"
    )
    assert not _read_output_should_be_protected(output, command="git show HEAD:src")
    assert _read_output_should_be_protected(output, command="git show HEAD:notes.txt")


@pytest.mark.parametrize(
    "command",
    [
        "cat notes.txt",
        "git show HEAD:notes.txt",
        "git show HEAD:src; cat notes.txt",
        "git show HEAD:src | cat - notes.txt",
    ],
)
def test_file_can_start_with_a_git_tree_header(command: str) -> None:
    assert _read_output_should_be_protected(
        "tree HEAD:src\n\nKeep this note unchanged.\n", command=command
    )


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        # Shell operators inside a quoted sed script are part of the argument (#4478).
        ("sed -n '/x >/p' foo.py", True),
        ("sed -n '/x >> y/p' foo.py", True),
        ('sed -n "/a > b/p" foo.py', True),
        ("sed -n '/a|b/p' foo.py", True),
        ("sed -n '/a;b/p' foo.py", True),
        ("sed -n '/a && b/p' foo.py", True),
        ("sed -n '/ tee /p' foo.py", True),
        ("cat 'a > b.py'", True),
        # An escaped operator is a literal argument too.
        (r"cat foo.py \> out", True),
        # Real operators next to a quoted script still count.
        ("sed -n '/x >/p' foo.py > out.txt", False),
        ("sed -n '/a|b/p' foo.py | tee out.txt", False),
        ("sed -n '/a;b/p' foo.py; echo done", True),
        ("echo '>' && sed 's/a/b/' foo.py", False),
        # The -c argument of a shell is quoted at the outer level; the inner
        # command is checked on its own.
        ('bash -lc "cat foo.py > copy.py"', False),
        ('bash -lc "cat foo.py | tee copy.py"', False),
        ('bash -lc "cat foo.py"', True),
        # A backslash-newline is a line continuation: the write on the next line
        # still counts (review of #4646).
        ("cat foo.py \\\n> copy.py", False),
        ("cat foo.py \\\n>> copy.py", False),
        ("cat foo.py | \\\ntee copy.py", False),
        ("sed -n '/x >/p' foo.py \\\n> out.txt", False),
        ("sed -n '1,60p' \\\nfoo.py", True),
        # A comment ends at the newline; its quote marks do not open a quote that
        # would hide the next line's separators (review of #4646).
        ('echo start # " unclosed in comment\nls; cat foo.py', True),
        ("echo ok # author's note\ntrue; cat foo.py", True),
        ("cat foo.py # > not a redirect", True),
        # A hash inside a word is not a comment.
        ("cat foo#bar.py > out.txt", False),
    ],
)
def test_quoted_shell_operators_are_arguments(command: str, expected: bool) -> None:
    assert _is_read_command(command) is expected


def test_heredoc_body_is_not_split_into_a_bogus_read() -> None:
    """A `;` inside a heredoc body must not produce a segment that looks like a
    read — the command as a whole writes a file."""
    command = "cat > foo.py <<EOF\nprint(1); head -5 bar.py\nEOF"
    assert _is_read_command(command) is False


@pytest.mark.parametrize("flag", ["-n", "-ne", "-En", "--quiet", "--silent"])
@pytest.mark.parametrize("comment", ["", " # avoid -i here", " # --unknown", " # author's note"])
def test_quiet_sed_output_reaches_read_protection(flag: str, comment: str, monkeypatch) -> None:
    monkeypatch.setenv("HEADROOM_PROTECT_READS", "1")
    monkeypatch.setenv("HEADROOM_SHELL_RESULT_MIN_CHARS", "2000")
    # Sixty source lines exceed the small-shell shortcut and reach read protection.
    content = "".join(
        f"def compute_{i}(value):\n"
        "    return value * 2  # Preserve this source exactly for a later patch.\n"
        for i in range(30)
    )
    assert len(content) >= 2000
    messages = [
        {"role": "user", "content": "Read the module."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "read-1",
                    "type": "function",
                    "function": {
                        "name": "Bash",
                        "arguments": json.dumps({"command": f"sed {flag} '1,60p' foo.py{comment}"}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "read-1", "content": content},
    ]
    router = ContentRouter(
        ContentRouterConfig(
            enable_code_aware=False,
            enable_kompress=False,
            protect_analysis_context=False,
            protect_recent_reads_fraction=0.0,
        )
    )
    result = router.apply(messages, EstimatingTokenCounter(), protect_recent=0)
    assert "router:shell_small_result_verbatim" not in result.transforms_applied
    assert "router:read_protected" in result.transforms_applied
    assert result.messages[2]["content"] == content


def test_cat_note_with_tree_header_reaches_read_protection(monkeypatch) -> None:
    monkeypatch.setenv("HEADROOM_PROTECT_READS", "1")
    monkeypatch.setenv("HEADROOM_SHELL_RESULT_MIN_CHARS", "2000")
    content = "tree t:src\n\n" + "".join(
        f"Step {i}: Preserve this deployment note exactly for the follow-up.\n" for i in range(40)
    )
    messages = [
        {"role": "user", "content": "Read the deployment note."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "read-note",
                    "type": "function",
                    "function": {
                        "name": "Bash",
                        "arguments": json.dumps({"command": "cat notes.txt"}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "read-note", "content": content},
    ]
    router = ContentRouter(
        ContentRouterConfig(
            enable_code_aware=False,
            enable_kompress=False,
            protect_analysis_context=False,
            protect_recent_reads_fraction=0.0,
        )
    )

    result = router.apply(messages, EstimatingTokenCounter(), protect_recent=0)

    assert "router:shell_small_result_verbatim" not in result.transforms_applied
    assert "router:read_protected" in result.transforms_applied
    assert result.messages[2]["content"] == content


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("sed -n '1,60p' foo.py # avoid -i here", True),
        ("sed -n '1,60p' foo.py # --unknown", True),
        ("sed -n '1,60p' foo.py # author's note", True),
        ("sed -n '1,60p' foo.py # unclosed \"quote", True),
        ("sed -n '1,60p' 'foo#bar.py'", True),
        ('sed -n "1,60p" "foo#bar.py"', True),
        ("sed -n '1,60p' foo#bar.py", True),
        (r"sed -n '1,60p' foo\#bar.py", True),
        ("sed -n '/# marker/p' foo.py", True),
        # Literal hashes must not hide real in-place options that follow them.
        ("sed -n '1,60p' foo#bar.py -i", False),
        ("sed -n '1,60p' 'foo#bar.py' -i", False),
        (r"sed -n '1,60p' foo\#bar.py -i", False),
        (r"sed -n '1,60p' foo\ #bar.py -i", False),
        ("sed -n '/# marker/p' foo.py -i", False),
        ("sed -n '1,60p' foo.py -i # --quiet", False),
        ("sed -n 'unterminated # quote", False),
    ],
)
def test_sed_shell_comments_and_literal_hashes(command: str, expected: bool) -> None:
    assert _is_read_command(command) is expected


def _numbered(text: str, start: int = 1) -> str:
    """``text`` as ``cat -n`` prints it."""
    return "".join(f"{n:>6}\t{line}\n" for n, line in enumerate(text.splitlines(), start))


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("start", [1, 240])
def test_line_numbered_source_read_stays_protected(monkeypatch, backend: str, start: int) -> None:
    # The line-number column read as a TSV column released `cat -n` reads of code (#5245).
    import inspect
    import json.decoder

    monkeypatch.setenv("HEADROOM_DETECT_BACKEND", backend)
    source = inspect.getsource(json.decoder)
    assert _read_output_should_be_protected(source, command="cat foo.py")
    assert _read_output_should_be_protected(_numbered(source, start), command="cat -n foo.py")


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_batched_line_numbered_source_reads_stay_protected(monkeypatch, backend: str) -> None:
    # Each file of a batched read restarts its numbering at 1.
    import inspect
    import json.decoder
    import json.encoder

    monkeypatch.setenv("HEADROOM_DETECT_BACKEND", backend)
    decoder, encoder = inspect.getsource(json.decoder), inspect.getsource(json.encoder)
    batched = _numbered(decoder) + _numbered(encoder)
    assert _read_output_should_be_protected(batched, command="cat -n a.py; cat -n b.py")
    assert _read_output_should_be_protected(batched, command="nl -ba a.py && nl -ba b.py")


def test_line_numbered_data_read_is_still_released(monkeypatch) -> None:
    monkeypatch.setenv("HEADROOM_DETECT_BACKEND", "python")
    tsv = "\n".join(f"{i}\tuser_{i}\tcity_{i % 5}\t{i * 3}" for i in range(1, 31))
    csv = "id,name,city\n" + "\n".join(f"{i},user_{i},city_{i % 5}" for i in range(30))
    # Ids that do not count up by one are a column of the table, not line numbers.
    gapped = "\n".join(f"{i * 7}\tuser_{i}\tcity_{i % 5}\t{i * 3}" for i in range(1, 31))
    assert not _read_output_should_be_protected(tsv, command="cat data.tsv")
    assert not _read_output_should_be_protected(_numbered(csv), command="cat -n data.csv")
    assert not _read_output_should_be_protected(
        _numbered(csv) + _numbered(csv), command="cat -n a.csv b.csv"
    )
    assert not _read_output_should_be_protected(gapped, command="cat data.tsv")


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize(
    "command", ["cat -n a.csv; cat -n b.py", "cat -n a.csv b.py", "nl -ba a.csv && nl -ba b.py"]
)
def test_numbered_data_then_source_read_stays_protected(
    monkeypatch, backend: str, command: str
) -> None:
    # A leading CSV fills the tabular detector's 20-row sample, so judging the
    # joined files released the source read after it. One `cat -n` keeps
    # counting across files, so there is no reset to split on either.
    import inspect
    import json.decoder

    monkeypatch.setenv("HEADROOM_DETECT_BACKEND", backend)
    csv = "".join(f"Palo Alto library,North Market {i},{i * 3},open\n" for i in range(30))
    source = inspect.getsource(json.decoder)
    if command == "cat -n a.csv b.py":
        text = _numbered(csv + source)
    else:
        text = _numbered(csv) + _numbered(source)
    assert _read_output_should_be_protected(text, command=command)


def test_raw_sequential_id_tsv_is_still_released(monkeypatch) -> None:
    # Without a numbering command the id column is part of the file, not line numbers.
    monkeypatch.setenv("HEADROOM_DETECT_BACKEND", "python")
    tsv = "\n".join(f"{i}\titem_{i:05d}" for i in range(1, 301))
    assert not _read_output_should_be_protected(tsv, command="cat data.tsv")
    assert not _read_output_should_be_protected(tsv, command="head -n 300 data.tsv")


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize(
    ("table", "tail"),
    [
        (
            "".join(f"Palo Alto library,North Market {i},{i * 3},open\n" for i in range(30)),
            "from .x import a, b\nfrom .y import c, d\n__all__ = [a, b]\n",
        ),
        (
            "".join(f"user_{i}\tcity_{i % 5}\t{i * 3}\n" for i in range(30)),
            "import os\n\n\ndef main():\n    return os.getcwd()\n",
        ),
    ],
    ids=["csv", "tsv"],
)
def test_numbered_table_then_short_source_stays_protected(
    monkeypatch, backend: str, table: str, tail: str
) -> None:
    # A few lines of code after a table fit inside the detector's tolerance for
    # odd rows, and one `cat -n` gives them no numbering restart to split on.
    monkeypatch.setenv("HEADROOM_DETECT_BACKEND", backend)
    assert _read_output_should_be_protected(_numbered(table + tail), command="cat -n a.csv b.py")


def test_codex_argv_numbered_source_read_stays_protected(monkeypatch) -> None:
    # Codex sends shell calls as an argv list, which is flattened before the check.
    import inspect
    import json.decoder

    monkeypatch.setenv("HEADROOM_DETECT_BACKEND", "python")
    command = _tool_call_command_text({"command": ["bash", "-lc", "cat -n a.py"]})
    assert command == "bash -lc cat -n a.py"
    text = _numbered(inspect.getsource(json.decoder))
    assert _read_output_should_be_protected(text, command=command)


@pytest.mark.parametrize(
    ("command", "numbers"),
    [
        ("cat -n a.py", True),
        ("cat -An a.py", True),
        ("cat -s -b a.py", True),
        ("cat --number a.py", True),
        ("cat a.py -n", True),
        ("/bin/cat -n a.py", True),
        ("sudo cat -n a.py", True),
        ("command cat -n a.py", True),
        ("cd /repo && cat -n a.py", True),
        ("bash -lc 'cat -n a.py'", True),
        ("bash -lc cat -n a.py", True),
        ("sh -c 'wc -l a.py; cat -n a.py'", True),
        ("sed -n '1,40p' a.py | nl -ba", True),
        ("cat -n<a.py", True),
        ("cat -n <a.py", True),
        ("cat a.py | awk '{printf \"%d\\t%s\\n\", NR, $0}'", True),
        ("cat a.py | awk -v OFS='\\t' '{print NR, $0}'", True),
        ("cat a.py | gawk '{print FNR \"\\t\" $0}'", True),
        ("cat a.py | awk 'BEGIN {OFS=\"\\t\"} {print NR, $0}'", True),
        ("cat a.py", False),
        ("cat -s a-nb.py", False),
        ("cat -- -n", False),
        ("cat a.py | head -n 5", False),
        ("bash -lc 'cat a.py'", False),
        ("head -n 40 a.py", False),
        ("sed -n '1,40p' a.py", False),
        ("cat <a.py", False),
        ('cat "a.py<-n"', False),
        ("cat a.py\\<-n", False),
        ("cat data.tsv | awk -F'\\t' 'NR > 1'", False),
        ("cat a.py | awk '{print NR \": \" $0}'", False),
        ("cat a.py | awk -f number.awk", False),
        ("cat data.tsv | awk -F'\\t' -v OFS='\\t' 'NR>1 {print $1, $2}'", False),
        ("cat data.tsv | awk -F'\\t' 'NR>1 {print $1 \"\\t\" $2}'", False),
        ("cat a.py | awk '{print \"NR\\t\" $0}'", False),
    ],
)
def test_line_numbering_command(command: str, numbers: bool) -> None:
    assert _command_numbers_lines(command) is numbers


@pytest.mark.parametrize(
    "command", ["cat -n<a.py", "cat a.py | awk '{printf \"%d\\t%s\\n\", NR, $0}'"]
)
def test_redirected_and_awk_numbered_source_reads_stay_protected(monkeypatch, command: str) -> None:
    # `cat -n<a.py` hid `-n` inside one shlex word, and an awk stage that prints
    # NR and a tab was not seen as numbering, so the column released the source.
    import inspect
    import json.decoder

    monkeypatch.setenv("HEADROOM_DETECT_BACKEND", "python")
    source = inspect.getsource(json.decoder)
    if "awk" in command:
        text = "".join(f"{n}\t{line}\n" for n, line in enumerate(source.splitlines(), 1))
    else:
        text = _numbered(source)
    assert _is_read_command(command)
    assert _read_output_should_be_protected(text, command=command)


def test_numbered_csv_with_quoted_delimiter_is_still_released(monkeypatch) -> None:
    # A quoted comma is part of its field, so the row still has three columns.
    # Row 25 is past the detector's sample, which only the width check reads.
    monkeypatch.setenv("HEADROOM_DETECT_BACKEND", "python")
    rows = [f"{i},Boston,open" for i in range(1, 300)]
    rows[24] = '25,"Annapolis, MD",open'
    csv = "id,city,status\n" + "\n".join(rows)
    assert not _read_output_should_be_protected(_numbered(csv), command="cat -n data.csv")


def test_numbered_csv_with_quoted_delimiter_in_every_row_is_released(monkeypatch) -> None:
    # The detector counts raw commas, so it reports four columns for these
    # three-field rows. The width check must read parsed fields, not that count.
    monkeypatch.setenv("HEADROOM_DETECT_BACKEND", "python")
    rows = [f'{i},"Boston, MA",open' for i in range(1, 300)]
    csv = "id,city,status\n" + "\n".join(rows)
    assert not _read_output_should_be_protected(_numbered(csv), command="cat -n data.csv")


@pytest.mark.parametrize(
    "command",
    [
        "cat data.tsv | awk -F'\\t' -v OFS='\\t' 'NR>1 {print $1, $2}'",
        "cat data.tsv | awk -F'\\t' 'NR>1 {print $1 \"\\t\" $2}'",
    ],
)
def test_awk_reshape_of_sequential_id_tsv_is_still_released(monkeypatch, command: str) -> None:
    # NR only picks the rows here; the leading ids are the file's own column.
    monkeypatch.setenv("HEADROOM_DETECT_BACKEND", "python")
    tsv = "".join(f"{i}\titem_{i:05d}\n" for i in range(1, 301))
    assert not _read_output_should_be_protected(tsv, command=command)
