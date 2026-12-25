"""Tests for the PowerShell word splitter used on Windows Codex commands."""

from __future__ import annotations

import pytest

from headroom.shell_words import is_windows_dir, program_name, split_powershell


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
