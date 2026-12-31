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

# What :func:`split_powershell` puts for an unquoted ``,`` when asked to mark
# arrays: ``gc a.py,b.py`` reads two files, ``gc 'a,b.py'`` reads one.
ARRAY_SEP = "\x1e"
# What it puts before a quoted or escaped leading `-` when marking: `'-a.txt'`
# is a file named `-a.txt`, never a parameter. Callers strip it from words.
LITERAL_DASH = "\x1f"

# In PowerShell `cat`, `gc` and `type` are all Get-Content (names lowercased).
GET_CONTENT_NAMES = frozenset({"get-content", "gc", "type", "cat"})
_GET_CONTENT_PATH_PARAMS = frozenset({"-path", "-literalpath", "-lp", "-pspath"})
_GET_CONTENT_VALUE_PARAMS = frozenset(
    {
        *("-totalcount", "-head", "-first", "-tail", "-last", "-readcount"),
        *("-encoding", "-delimiter", "-stream", "-filter", "-include", "-exclude"),
        "-credential",
        # PowerShell's common parameters that take a value, with their aliases
        # (`-ErrorAction Stop`): every cmdlet accepts them.
        *("-erroraction", "-ea", "-warningaction", "-wa", "-informationaction", "-infa"),
        *("-progressaction", "-proga", "-errorvariable", "-ev", "-warningvariable", "-wv"),
        *("-informationvariable", "-iv", "-outvariable", "-ov", "-outbuffer", "-ob"),
        *("-pipelinevariable", "-pv"),
    }
)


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


def split_powershell(text: str, *, mark_arrays: bool = False) -> list[str]:
    """Return the words of ``text`` with PowerShell quoting removed.

    With ``mark_arrays`` an unquoted ``,`` (an array separator) becomes
    :data:`ARRAY_SEP`, so a quoted comma in a filename stays part of it, and a
    quoted or escaped ``-`` that starts a word or array element is preceded by
    :data:`LITERAL_DASH`, so ``'-a.txt'`` is not read as a parameter.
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
        elif ch.isspace() or (ch == "`" and _line_break_at(text, i + 1)):
            # A backtick ending a line continues the command: a word boundary.
            if in_word:
                words.append("".join(word))
                word, in_word = [], False
            if ch == "`":
                i += 1 + _line_break_at(text, i + 1)
                continue
        else:
            in_word = True
            starts_element = not word or word[-1] == ARRAY_SEP
            if mark_arrays and starts_element and ch in "'\"`" and text.startswith("-", i + 1):
                word.append(LITERAL_DASH)
            if ch in "'\"":
                quote = ch
            elif ch == "`" and i + 1 < n:
                word.append(text[i + 1])
                i += 2
                continue
            else:
                word.append(ARRAY_SEP if ch == "," and mark_arrays else ch)
        i += 1
    if quote:
        raise ValueError("No closing quotation")
    if in_word:
        words.append("".join(word))
    return words


def get_content_paths(args: list[str]) -> list[str]:
    """The files a ``Get-Content`` call (or its ``cat``/``gc``/``type`` alias) reads.

    ``args`` come from :func:`split_powershell` with ``mark_arrays``. Parameter
    names ignore case and take a value as the next word or after a colon
    (``-TotalCount 50``, ``-Path:a.py``); only ``-Path``/``-LiteralPath`` values
    and bare words are files, and an array (``a.py,b.py``) is one per element.
    An array may be spaced (``-Include *.py, *.txt``): its elements are one value.
    """
    paths: list[str] = []
    words = iter(_join_arrays(args))
    for word in words:
        if word.startswith("-") and len(word) > 1:
            name, colon, value = word.partition(":")
            if name.lower() in _GET_CONTENT_PATH_PARAMS:
                paths.append(value if colon else next(words, ""))
            elif name.lower() in _GET_CONTENT_VALUE_PARAMS and not colon:
                next(words, None)
            continue
        paths.append(word)
    return [p.replace(LITERAL_DASH, "") for joined in paths for p in joined.split(ARRAY_SEP) if p]


# A cmdlet name (Verb-Noun); its arguments can be arrays, a native program's cannot.
_CMDLET_NAME = re.compile(r"^[a-z]+-[a-z]+$")


def ends_in_array_separator(statement: str) -> bool:
    """Whether ``statement`` ends in a ``,`` that continues an array on the next line.

    Only an unescaped comma after a cmdlet's arguments does (``gc a.py,`` then
    ``b.py``). A native program such as ``rg`` gets the comma as text, and so
    does an escaped one (``gc a`,``), so the next line is a new statement.
    """
    text = statement.rstrip()
    if not text.endswith(","):
        return False
    before = text[:-1]
    if (len(before) - len(before.rstrip("`"))) % 2:
        return False
    words = before.split(None, 1)
    if len(words) < 2:
        return False
    name = program_name(words[0], True)
    return name in GET_CONTENT_NAMES or bool(_CMDLET_NAME.match(name))


def _line_break_at(text: str, i: int) -> int:
    """Length of the line break (``\\n`` or ``\\r\\n``) starting at ``text[i]``, else 0."""
    if text.startswith("\r\n", i):
        return 2
    return 1 if text.startswith("\n", i) else 0


def _continues(statement: str) -> bool:
    """Whether a line break after ``statement`` continues it (a pipe or an array)."""
    return statement.rstrip().endswith("|") or ends_in_array_separator(statement)


def split_statements(text: str) -> list[str]:
    """The statements of a PowerShell command line, split at unquoted ``;`` and newlines.

    A backtick escapes the next character outside single quotes, so
    ``gc a`;b.txt`` is one statement, and a backtick before a line break (LF or
    CRLF) continues the line. So does a line ending in ``|`` (the pipeline goes
    on) or in an array's ``,`` (see :func:`ends_in_array_separator`). Empty
    statements are dropped.
    """
    statements: list[str] = []
    start = 0
    quote = ""
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == "`" and quote != "'":
            i += 1 + (_line_break_at(text, i + 1) or 1)
            continue
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
        elif ch == ";" or (ch == "\n" and not _continues(text[start:i])):
            statements.append(text[start:i])
            start = i + 1
        i += 1
    statements.append(text[start:])
    return [st.strip() for st in statements if st.strip()]


def _join_arrays(words: list[str]) -> list[str]:
    """``words`` with each spaced array (``a.py,`` ``b.py``) put back into one word."""
    joined: list[str] = []
    for word in words:
        if joined and (joined[-1].endswith(ARRAY_SEP) or word.startswith(ARRAY_SEP)):
            joined[-1] += word
        else:
            joined.append(word)
    return joined
