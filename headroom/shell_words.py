"""Split a PowerShell command line into words, the way PowerShell does.

Transcript tooling (``headroom.audit``, ``headroom.learn``) splits recorded shell
commands with :func:`shlex.split`, whose POSIX rules treat ``\\`` as an escape.
PowerShell does not: there ``\\`` is a path separator, the escape character is
the backtick, single-quoted text is literal (``''`` is one quote) and a doubled
quote inside double quotes is one quote. Splitting ``Get-Content src\\app.py``
with POSIX rules yields ``srcapp.py``; this keeps ``src\\app.py``.

Codex records a ``workdir`` with every shell call, and on Windows it runs those
calls in PowerShell, so a drive-letter or UNC ``workdir`` marks a command to
split with :func:`split_powershell`.
"""

from __future__ import annotations

import ntpath
import re

# A drive (`C:\`, `C:/`) or a share written with backslashes (`\\server`).
_WINDOWS_DIR = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\[^\\/])")
_WINDOWS_EXECUTABLE_SUFFIXES = (".exe", ".cmd", ".bat", ".com")


def is_windows_dir(path: object) -> bool:
    """True when ``path`` is an absolute Windows directory (a drive or a share)."""
    return isinstance(path, str) and bool(_WINDOWS_DIR.match(path))


def program_name(word: str, windows: bool) -> str:
    """The program a command's first word runs.

    ``/usr/bin/rg`` runs ``rg``. On Windows ``C:\\Git\\cmd\\git.exe`` runs ``git``
    and ``npm.cmd`` runs ``npm``; names there are lowercased, as PowerShell
    matches commands without case (``Get-Content`` is ``get-content``).
    """
    if not windows:
        return word.rsplit("/", 1)[-1]
    name = ntpath.basename(word).lower()
    for suffix in _WINDOWS_EXECUTABLE_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def split_powershell(text: str) -> list[str]:
    """Return the words of ``text`` with PowerShell quoting removed.

    Raises :class:`ValueError` on an unclosed quote, as :func:`shlex.split`
    does, so callers can share one fallback for both.
    """
    words: list[str] = []
    word: list[str] = []
    in_word = False
    quote = ""
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if quote:
            if ch == quote:
                if text.startswith(quote * 2, i):  # '' or "" inside quotes: one quote
                    word.append(quote)
                    i += 2
                    continue
                quote = ""
            elif ch == "`" and quote == '"' and i + 1 < n:
                word.append(text[i + 1])
                i += 2
                continue
            else:
                word.append(ch)
        elif ch.isspace():
            if in_word:
                words.append("".join(word))
                word, in_word = [], False
        else:
            in_word = True
            if ch in "'\"":
                quote = ch
            elif ch == "`" and i + 1 < n:
                word.append(text[i + 1])
                i += 2
                continue
            else:
                word.append(ch)
        i += 1
    if quote:
        raise ValueError("No closing quotation")
    if in_word:
        words.append("".join(word))
    return words
