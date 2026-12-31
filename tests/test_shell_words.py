"""Tests for the PowerShell word splitter used on Windows Codex commands."""

from __future__ import annotations

import pytest

from headroom.shell_words import (
    ARRAY_SEP,
    ends_in_array_separator,
    get_content_paths,
    is_windows_dir,
    program_name,
    split_powershell,
    split_statements,
)


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("Get-Content src\\app.py", ["Get-Content", "src\\app.py"]),
        ("cat C:\\repo\\src\\app.py", ["cat", "C:\\repo\\src\\app.py"]),
        ("gc 'src\\my file.py'", ["gc", "src\\my file.py"]),
        ('gc "src\\my file.py"', ["gc", "src\\my file.py"]),
        ("echo 'it''s'", ["echo", "it's"]),
        ('echo "say ""hi"""', ["echo", 'say "hi"']),
        ("echo a` b", ["echo", "a b"]),
        ('echo "a`"b"', ["echo", 'a"b']),
        ("echo 'a`b'", ["echo", "a`b"]),
        ('rg "foo\\(" src', ["rg", "foo\\(", "src"]),
        ("echo ''", ["echo", ""]),
        ("  a \t b  ", ["a", "b"]),
        ("", []),
    ],
)
def test_split_powershell(text, words):
    assert split_powershell(text) == words


@pytest.mark.parametrize("text", ["gc 'src\\app.py", 'gc "src\\app.py'])
def test_unclosed_quote_raises(text):
    with pytest.raises(ValueError):
        split_powershell(text)


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("C:\\repo", True),
        ("c:/repo", True),
        ("\\\\server\\share", True),
        ("/repo", False),
        ("C:", False),
        ("", False),
        (None, False),
        (["C:\\repo"], False),
    ],
)
def test_is_windows_dir(path, expected):
    assert is_windows_dir(path) is expected


@pytest.mark.parametrize(
    ("word", "windows", "name"),
    [
        ("C:\\Git\\cmd\\git.exe", True, "git"),
        ("npm.cmd", True, "npm"),
        ("Get-Content", True, "get-content"),
        ("/usr/bin/cat", False, "cat"),
        ("Cat", False, "Cat"),
    ],
)
def test_program_name(word, windows, name):
    assert program_name(word, windows) == name


def test_mark_arrays_marks_only_unquoted_commas():
    words = split_powershell("gc a.py,b.py 'c,d.py' \"e,f.py\" g`,h.py", mark_arrays=True)

    assert words == ["gc", f"a.py{ARRAY_SEP}b.py", "c,d.py", "e,f.py", "g,h.py"]
    assert split_powershell("gc a.py,b.py") == ["gc", "a.py,b.py"]


@pytest.mark.parametrize(
    ("command", "paths"),
    [
        ("gc a.py", ["a.py"]),
        ("gc LICENSE -Raw", ["LICENSE"]),
        ("gc -Path a.py -TotalCount 5", ["a.py"]),
        ("gc -path:a.py -Tail:5", ["a.py"]),
        ("gc -LiteralPath 'a,b.py' -Encoding utf8", ["a,b.py"]),
        ("gc -Filter *.py -Path src", ["src"]),
        ("gc a.py,b.py", ["a.py", "b.py"]),
        ("gc -Include *.py, *.txt -Path .\\*", [".\\*"]),
        ("gc -Include *.py ,*.txt -Path src", ["src"]),
        ("gc -Path a.py, b.py -Tail 5", ["a.py", "b.py"]),
        ("gc a.py , b.py", ["a.py", "b.py"]),
        ("gc 'a,' b.py", ["a,", "b.py"]),
        # A quoted or escaped leading dash names a file, not a parameter.
        ("gc '-draft.txt', 'notes.txt'", ["-draft.txt", "notes.txt"]),
        ('gc "-draft.txt"', ["-draft.txt"]),
        ("gc `-draft.txt", ["-draft.txt"]),
        ("gc notes.txt,'-draft.txt' -Raw", ["notes.txt", "-draft.txt"]),
        ("gc -Path", []),
        ("gc -ErrorAction Stop notes.txt", ["notes.txt"]),
        ("gc -EA Stop -WarningVariable w -Raw notes.txt", ["notes.txt"]),
    ],
)
def test_get_content_paths(command, paths):
    assert get_content_paths(split_powershell(command, mark_arrays=True)[1:]) == paths


@pytest.mark.parametrize(
    ("text", "statements"),
    [
        ("gc a.py; gc b.py", ["gc a.py", "gc b.py"]),
        ("gc a`;b.txt", ["gc a`;b.txt"]),
        ("gc 'a;b.txt'; x", ["gc 'a;b.txt'", "x"]),
        ('gc "a;b`";c.txt"', ['gc "a;b`";c.txt"']),
        ("gc a.py\ngc b.py", ["gc a.py", "gc b.py"]),
        ("gc a.py `\n  -Raw", ["gc a.py `\n  -Raw"]),
        ("; gc a.py ;", ["gc a.py"]),
        (";", []),
        ("gc a.py\r\ngc b.py", ["gc a.py", "gc b.py"]),
        ("gc a.py `\r\n  -Raw", ["gc a.py `\r\n  -Raw"]),
        ("gc a.py |\n  Select-Object -First 5", ["gc a.py |\n  Select-Object -First 5"]),
        ("gc a.py,\r\n  b.py", ["gc a.py,\r\n  b.py"]),
        ("rg TODO,\ngc a.py", ["rg TODO,", "gc a.py"]),
        ("gc a`,\ngc b.py", ["gc a`,", "gc b.py"]),
    ],
)
def test_split_statements(text, statements):
    assert split_statements(text) == statements


@pytest.mark.parametrize("text", ["gc a.py `\n  -Raw", "gc a.py `\r\n  -Raw", "gc `\na.py -Raw"])
def test_a_backtick_line_continuation_is_whitespace(text):
    assert split_powershell(text) == ["gc", "a.py", "-Raw"]


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        ("gc a.py,", True),
        ("Get-Content -Path a.py, ", True),
        ("Select-String -Path a.py,", True),
        ("gc 'a.py',", True),
        ("gc a``,", True),  # an escaped backtick, then a real comma
        ("rg TODO,", False),
        ("git.exe log --format=%h,", False),
        ("gc a`,", False),
        ("gc 'a,'", False),
        ("gc,", False),
        ("gc a.py", False),
    ],
)
def test_ends_in_array_separator(statement, expected):
    assert ends_in_array_separator(statement) is expected
