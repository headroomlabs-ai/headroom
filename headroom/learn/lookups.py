"""Lookups repeated across sessions — the rediscovery a repo map prevents.

A loop (:mod:`headroom.learn.loops`) is one session repeating itself. A
repository that changes slowly produces a second kind of waste: every new
session reads the same files and runs the same searches to find its way
around, because what an earlier session learned about the layout is gone.
None of those calls fails and none repeats within its own session, so failure
analysis and loop detection both miss them, yet they are where much of a
session's tokens go before its first edit. A short map of where things live,
written once into the context file, sends the next session straight there.

This module keys every lookup a session made — a file read (a read tool, or
``cat``/``head``/``tail``/``nl``/``sed -n`` in a shell), a search (a grep tool,
``grep``/``rg``), a listing (a glob tool, ``ls``/``find``/``tree``) — and
reports the keys that recur across sessions, with their measured output
tokens. It also measures the orientation phase: the calls and tokens a session
spends before its first edit.

A subagent's transcript counts with the session that spawned it: one session
and its two helpers reading a file is one session, not three. A session that
ran outside the project (Codex pools every repository's rollouts into one
project) does not count, and only paths inside the project become keys.
"""

from __future__ import annotations

import ntpath
import posixpath
import re
import shlex
import statistics
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from ..shell_words import (
    ARRAY_SEP,
    GET_CONTENT_NAMES,
    LITERAL_DASH,
    ends_in_array_separator,
    get_content_paths,
    is_windows_dir,
    program_name,
    split_powershell,
)
from .loops import _tokens
from .models import SessionData, ToolCall

# Sessions a lookup must appear in before it counts as rediscovery. Three, as
# for loops: two sessions touching one central file is ordinary, three is a
# pattern a map would have saved.
DEFAULT_MIN_SESSIONS = 3

# Files past this size are not opened to count their lines.
_MAX_COUNTED_BYTES = 8 * 1024 * 1024

_READ_COMMANDS = frozenset({"cat", "head", "tail", "nl", "less", "more", "bat"})
_SEARCH_COMMANDS = frozenset({"grep", "egrep", "fgrep", "rg"})
_LIST_COMMANDS = frozenset({"ls", "find", "tree"})
_EDIT_TOOLS = frozenset({"edit", "multiedit", "write", "notebookedit", "apply_patch"})

# Flags of the shell commands above that take a separate value, which must not
# be read as a file operand or a search pattern.
_VALUE_FLAGS: dict[str, frozenset[str]] = {
    "head": frozenset({"-n", "-c", "--lines", "--bytes"}),
    "tail": frozenset({"-n", "-c", "--lines", "--bytes"}),
    "bat": frozenset({"-r", "--line-range", "-l", "--language"}),
    "grep": frozenset(
        {
            *("-e", "-f", "-m", "-A", "-B", "-C", "--regexp", "--file", "--max-count"),
            *("--context", "--after-context", "--before-context"),
            *("--include", "--exclude", "--exclude-dir"),
        }
    ),
    "rg": frozenset(
        {
            *("-e", "-f", "-m", "-A", "-B", "-C", "-g", "-t", "-T", "-M", "-r", "-d", "-j", "-E"),
            *("--regexp", "--file", "--max-count", "--context", "--after-context"),
            *("--before-context", "--glob", "--iglob", "--type", "--type-not", "--replace"),
            *("--max-depth", "--max-columns", "--threads", "--encoding", "--sort", "--sortr"),
        }
    ),
    "sed": frozenset({"-e", "-f", "--expression", "--file"}),
    "tree": frozenset({"-L", "-I", "-P", "--filelimit"}),
}

# `find` tests naming what is looked for: their value keys the listing, as a
# glob tool's pattern does.
_FIND_NAME_TESTS = frozenset({"-name", "-iname", "-path", "-ipath", "-regex", "-iregex"})

# `_split_commands` puts this before each unquoted `<`/`>` operator. Quotes are
# gone once shlex has split the words, and a quoted "<div" or "x > 0" is a
# pattern, not a redirection.
_OP = "\x00"
_OPERATOR = re.compile(r"<<<|<<-?|<>|<&|<|>>|>&|>\||>")
_HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
_ENV_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
# A Windows path a read tool may pass: `C:\repo\a.py`, `C:/repo/a.py`, `\\server\share`.
_WINDOWS_ABSOLUTE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\)")
# A Windows directory a cd moves from: a drive, or a share written with
# backslashes. `//repo/src` is a POSIX path, whose `..` is `//repo`.
_WINDOWS_DIR = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\[^\\/])")
# `/tmp` stays a POSIX path even from a Windows directory (Git Bash).
_POSIX_ABSOLUTE = re.compile(r"^/(?![\\/])")
# A shell variable in a pattern (`"$name"`); a regex anchor (`return$`) is not one.
_SHELL_VAR = re.compile(r"(?<!\\)\$[A-Za-z_{(]")


@dataclass
class RepeatedLookup:
    """One file, search or listing that recurred across sessions."""

    kind: str  # "read" | "search" | "list"
    target: str  # a path, or `"pattern" in path`
    sessions: int  # distinct sessions it appears in, subagents counted with their parent
    calls: int
    tokens: int  # measured output tokens, summed over every call


@dataclass
class Orientation:
    """What sessions spend before their first edit."""

    sessions: int  # sessions that made at least one edit
    median_calls: float  # tool calls before the first edit
    token_share: float  # share of those sessions' output tokens before the first edit


def lookup_keys(
    tc: ToolCall, roots: tuple[Path, ...] = (), cwd: str | None = ""
) -> list[tuple[str, str]]:
    """The (kind, target) lookups one tool call made; [] for anything else.

    Paths are keyed relative to the deepest of ``roots`` (the project first,
    then its worktrees) holding them, so ``Read /repo/a.py`` and ``cat a.py``
    share a key; paths outside every root are not keys. ``cwd`` is where the
    session's relative paths start: absolute, or relative to the project
    ("" for its root); None when unknown, whose relative paths are then dropped.
    """
    data = tc.input_data if isinstance(tc.input_data, dict) else {}
    name = tc.name.lower()
    keys: list[tuple[str, str]] = []
    if name in ("bash", "shell"):
        command = data.get("command")
        workdir = data.get("workdir")  # Codex runs a call in its own directory
        start = cwd
        if isinstance(workdir, str) and workdir:
            start = _join(cwd, workdir)
        # A call that ran in a Windows directory ran in PowerShell (Codex on Windows).
        windows = is_windows_dir(workdir)
        keys = (
            _shell_lookups(command, roots, start, windows=windows)
            if isinstance(command, str)
            else []
        )
    elif name == "read":
        path = next((data[k] for k in ("file_path", "path", "absolute_path") if data.get(k)), "")
        keys = [("read", p) for p in _paths([str(path)], roots, cwd)] if path else []
    elif name in ("grep", "glob") and data.get("pattern"):
        where = [str(data.get("path") or ".")]
        target = _search_target(str(data["pattern"]), where, roots, cwd)
        keys = [("search" if name == "grep" else "list", target)] if target else []
    elif name == "ls":
        keys = [("list", p) for p in _paths([str(data.get("path") or ".")], roots, cwd)]
    # A key repeated within one call (`ls tests && ls tests`) is one lookup.
    return list(dict.fromkeys(keys))


def detect_repeated_lookups(
    sessions: list[SessionData],
    roots: tuple[Path, ...] = (),
    *,
    min_sessions: int = DEFAULT_MIN_SESSIONS,
) -> list[RepeatedLookup]:
    """Lookups made in at least ``min_sessions`` sessions, costliest first.

    A call whose ``tool_call_id`` was already seen is a resumed transcript
    replaying an earlier one, not a new lookup, and is skipped. Failed calls
    count too: re-trying a wrong path in session after session is rediscovery
    of the same missing fact.
    """
    seen_ids: set[str] = set()
    found: dict[tuple[str, str], RepeatedLookup] = {}
    in_sessions: dict[tuple[str, str], set[str]] = {}
    for index, session in enumerate(sessions):
        if _ran_elsewhere(session, roots):
            continue
        start = session.cwd
        # A subagent's transcript counts with the session that spawned it.
        conversation = session.parent_session_id or session.session_id or f"#{index}"
        for tc in session.tool_calls:
            if tc.tool_call_id:
                if tc.tool_call_id in seen_ids:
                    continue
                seen_ids.add(tc.tool_call_id)
            keys = lookup_keys(tc, roots, start)
            if not keys:
                continue
            share = _tokens(tc) // len(keys)
            for key in keys:
                entry = found.setdefault(key, RepeatedLookup(key[0], key[1], 0, 0, 0))
                entry.calls += 1
                entry.tokens += share
                in_sessions.setdefault(key, set()).add(conversation)
    repeated = []
    for key, entry in found.items():
        entry.sessions = len(in_sessions[key])
        if entry.sessions >= min_sessions:
            repeated.append(entry)
    repeated.sort(key=lambda r: (r.tokens, r.sessions), reverse=True)
    return repeated


def measure_orientation(
    sessions: list[SessionData], roots: tuple[Path, ...] = ()
) -> Orientation | None:
    """Calls and output tokens before the first edit, over sessions that edited.

    Sessions that ran outside ``roots``, or whose transcript does not say where
    they ran, are left out. Returns None when no session made an edit (nothing
    to measure against).
    """
    calls_before: list[int] = []
    tokens_before = tokens_total = 0
    for session in sessions:
        if session.cwd is None or _ran_elsewhere(session, roots):
            continue
        first_edit = next(
            (i for i, tc in enumerate(session.tool_calls) if tc.name.lower() in _EDIT_TOOLS),
            None,
        )
        if first_edit is None:
            continue
        calls_before.append(first_edit)
        tokens_before += sum(_tokens(tc) for tc in session.tool_calls[:first_edit])
        tokens_total += sum(_tokens(tc) for tc in session.tool_calls)
    if not calls_before:
        return None
    return Orientation(
        sessions=len(calls_before),
        median_calls=statistics.median(calls_before),
        token_share=tokens_before / tokens_total if tokens_total else 0.0,
    )


def format_lookups_for_digest(
    lookups: list[RepeatedLookup],
    orientation: Orientation | None,
    max_chars: int | None = None,
    roots: tuple[Path, ...] = (),
) -> str:
    """Render repeated lookups as a digest section, costliest first.

    A read of a file that exists under one of ``roots`` shows its line count,
    measured now, so a map entry can say a file is too large to read whole
    without the model guessing its size. With ``max_chars``, rendering stops at
    the first entry that would take the section past it. Returns "" when
    there is nothing to show.
    """
    if not lookups:
        return ""
    lines = [
        "=== Repeated Lookups Across Sessions ===",
        (
            "These files, searches and listings were looked up again in many separate "
            "sessions: each new session rediscovered where things live. A repo map entry "
            "(what lives where, with its path) lets the next session go straight there."
        ),
    ]
    if orientation is not None:
        lines.append(
            f"Before their first edit, the {orientation.sessions} sessions that edited code made "
            f"a median of {orientation.median_calls:g} tool calls and spent "
            f"{orientation.token_share:.0%} of their tool-output tokens."
        )
    lines.append("")
    used = sum(len(line) + 1 for line in lines)
    entries = []
    for lookup in lookups:
        lines_now = _line_count(lookup.target, roots) if lookup.kind == "read" else None
        size = f" ({lines_now:,} lines)" if lines_now is not None else ""
        entry = (
            f"- {lookup.kind} {lookup.target}{size}: {lookup.sessions} sessions, "
            f"{lookup.calls} calls, ~{lookup.tokens:,} tokens"
        )
        used += len(entry) + 1
        if max_chars is not None and used > max_chars:
            break
        entries.append(entry)
    if not entries:
        return ""
    return "\n".join([*lines, *entries, ""])


def _line_count(target: str, roots: tuple[Path, ...]) -> int | None:
    """Lines in ``target`` under the first root holding it, or None."""
    if Path(target).is_absolute():
        return None
    for root in roots:
        path = root / target
        try:
            if not path.is_file() or path.stat().st_size > _MAX_COUNTED_BYTES:
                continue
            with path.open("rb") as f:
                return sum(chunk.count(b"\n") for chunk in iter(lambda: f.read(1 << 16), b""))
        except OSError:
            continue
    return None


def _ran_elsewhere(session: SessionData, roots: tuple[Path, ...]) -> bool:
    """Whether ``session`` records starting outside every root.

    A session whose ``cwd`` is "" was grouped under the project by its scanner;
    one whose ``cwd`` is None does not say where it ran, so only its absolute
    paths can count.
    """
    return bool(session.cwd) and _project_path(session.cwd or "", roots, "") is None


def _relative(path: str, roots: tuple[Path, ...]) -> str:
    """``path`` relative to the deepest root holding it, else as given.

    Deepest first: a Claude Code worktree sits inside the repo
    (``.claude/worktrees/w``), and its files are keyed as the repo's.
    """
    for root in sorted(roots, key=lambda r: len(r.parts), reverse=True):
        try:
            return str(PurePosixPath(path).relative_to(PurePosixPath(root.as_posix())))
        except ValueError:
            continue
    return path


def _paths(paths: list[str], roots: tuple[Path, ...], cwd: str | None) -> list[str]:
    """Keys for path operands: the ones a repo map can name, relative to the project.

    A relative path is taken from ``cwd``, where a ``cd`` earlier in the
    command went ("" for where the session started, None for somewhere
    unknown, whose relative paths are then dropped). Shell variables, home
    paths and anything outside every root (scratch files, other checkouts,
    ``..``) are dropped.
    """
    keys = []
    for path in paths:
        key = None if "$" in path else _project_path(path, roots, cwd)
        if key is not None:
            keys.append(key)
    return keys


def _project_path(path: str, roots: tuple[Path, ...], cwd: str | None) -> str | None:
    """``path`` relative to the deepest root holding it, or None if no root does.

    A relative ``path`` is made absolute first (from ``cwd``, then from the
    project root), so ``.claude/worktrees/w/a.py`` from the project root and
    ``/repo/.claude/worktrees/w/a.py`` both resolve into the worktree.
    """
    joined = _join(cwd, path)
    if joined is None:
        return None
    path = joined
    if roots and not _is_absolute(path):
        path = posixpath.join(roots[0].as_posix(), path)
    if _WINDOWS_ABSOLUTE.match(path):
        return _windows_relative(path.replace("\\", "/"), roots)
    path = _relative(posixpath.normpath(path), roots)
    if _is_absolute(path) or path == ".." or path.startswith("../"):
        return None
    return path


def _windows_relative(path: str, roots: tuple[Path, ...]) -> str | None:
    """A Windows ``path`` (forward slashes) relative to the deepest root holding it.

    Windows paths compare without case (``c:/Repo`` is in ``C:/repo``), and a
    drive root (``C:/``) stays a root rather than becoming a relative ``C:``.
    """
    norm = posixpath.normpath(path)
    if norm.endswith(":"):
        norm += "/"
    folded = norm.casefold()
    for root in sorted(roots, key=lambda r: len(r.parts), reverse=True):
        base = posixpath.normpath(root.as_posix()).casefold().rstrip("/")
        if folded == base:
            return "."
        if folded.startswith(base + "/"):
            return norm[len(base) + 1 :]
    return None


def _join(base: str | None, path: str) -> str | None:
    """``path`` taken from ``base``; None when it is relative and ``base`` unknown.

    On Windows ``\\README.md`` is at the root of ``base``'s drive, not under it.
    """
    if _is_absolute(path):
        return path
    if path.startswith("\\") and base and _WINDOWS_ABSOLUTE.match(base):
        return ntpath.splitdrive(base)[0] + path
    return None if base is None else posixpath.join(base, path)


def _is_absolute(path: str) -> bool:
    return path.startswith(("/", "~")) or bool(_WINDOWS_ABSOLUTE.match(path))


def _search_target(
    pattern: str, paths: list[str], roots: tuple[Path, ...], cwd: str | None
) -> str | None:
    """``"pattern" in path, ...``, or None when no searched path can be named."""
    where = _paths(paths or ["."], roots, cwd)
    return f'"{pattern}" in {", ".join(where)}' if where else None


def _shell_lookups(
    command: str, roots: tuple[Path, ...], start: str | None, *, windows: bool = False
) -> list[tuple[str, str]]:
    """Lookups in a shell ``command``; ``windows`` splits it by PowerShell's rules."""
    keys: list[tuple[str, str]] = []
    cwd: str | None = start
    for segment, piped in _split_commands(_strip_heredocs(command), windows=windows):
        try:
            words = split_powershell(segment, mark_arrays=True) if windows else shlex.split(segment)
        except ValueError:
            continue
        words, writes = _without_redirects(words)
        while words and _ENV_ASSIGNMENT.match(words[0]):
            words = words[1:]
        # A pipeline's later commands only filter what its first one produced
        # (and a `cd` there runs in a subshell).
        if not words or piped:
            continue
        cmd = program_name(words[0], windows) if windows else PurePosixPath(words[0]).name
        if windows and cmd in GET_CONTENT_NAMES:
            if not writes:
                keys.extend(("read", p) for p in _paths(get_content_paths(words[1:]), roots, cwd))
            continue
        # Other commands get their arguments as typed: `rg -g a,b` is one glob.
        words = [w.replace(ARRAY_SEP, ",").replace(LITERAL_DASH, "") for w in words]
        if cmd in ("cd", "pushd"):
            cwd = _cd(words[1:], cwd)
        elif not writes:  # a command whose stdout goes to a file writes, not shows
            keys.extend(_command_lookups(cmd, words[1:], roots, cwd))
    return keys


def _cd(args: list[str], cwd: str | None) -> str | None:
    """Where ``cd args`` goes from ``cwd``; None for home, ``-`` or a variable."""
    target = next((a for a in args if not a.startswith("-")), None)
    if target is None or "$" in target or target.startswith("~"):
        return None
    # Once a session is in a Windows directory (a drive, or a backslash share),
    # every later cd resolves with ntpath, which keeps the drive or
    # share root (`C:\repo\..\..` is `C:\`; `\docs` is `C:\docs`) for
    # `_project_path` to reject when it is outside the project. Its result
    # keeps backslashes so the next cd still sees a Windows directory.
    if cwd is not None and _WINDOWS_DIR.match(cwd) and not _POSIX_ABSOLUTE.match(target):
        return ntpath.normpath(ntpath.join(cwd, target))
    path = _join(cwd, target)
    if path is None:
        return None
    if _WINDOWS_ABSOLUTE.match(path):
        return ntpath.normpath(path)
    return posixpath.normpath(path)


def _without_redirects(words: list[str]) -> tuple[list[str], bool]:
    """Drop redirections and their targets, and say whether stdout goes to a file.

    ``2>/dev/null``, ``2>&1`` and ``>&2`` leave stdout on screen; ``> f``,
    ``>> f``, ``1> f`` and ``&> f`` send it to a file.
    """
    kept: list[str] = []
    writes = False
    target_next = False
    for word in words:
        if target_next:
            target_next = False
            continue
        head, *ops = word.split(_OP)
        fd = head if ops and (head.isdigit() or head == "&") else ""
        if head and not fd:
            kept.append(head)
        for op in ops:
            match = _OPERATOR.match(op)
            operator, target = (match.group(), op[match.end() :]) if match else ("", op)
            if operator in (">", ">>", ">|") and fd in ("", "1", "&"):
                writes = True
            target_next = not target
    return kept, writes


def _strip_heredocs(command: str) -> str:
    """``command`` without heredoc bodies: their lines are data, not commands."""
    out: list[str] = []
    delimiter: str | None = None
    quote = ""
    for line in command.split("\n"):
        if delimiter is not None:
            if line.strip() == delimiter:
                delimiter = None
            continue
        out.append(line)
        delimiter, quote = _heredoc_delimiter(line, quote)
    return "\n".join(out)


def _heredoc_delimiter(line: str, quote: str = "") -> tuple[str | None, str]:
    """The delimiter of a heredoc this line opens, and the quote open at its end.

    ``quote`` is the quote still open from earlier lines: a ``<<EOF`` inside a
    quoted pattern, on this line or one a multiline quote spans, opens nothing.
    """
    delimiter: str | None = None
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "\\" and quote != "'":
            i += 2
            continue
        if quote:
            quote = "" if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif line.startswith("<<", i) and not line.startswith("<<<", i) and line[i - 1 : i] != "<":
            match = _HEREDOC.match(line, i)
            if match:
                delimiter = delimiter or match.group(2)
                i = match.end()
                continue
        i += 1
    return delimiter, quote


def _continues_on_next_line(current: list[str], piped: bool) -> bool:
    """Whether a PowerShell line break here continues the statement.

    It does after an array's comma (``gc a.py,`` then ``b.py``, but not
    ``rg TODO,``) and right after a pipe (``gc a.py |`` then
    ``Select-Object -First 5``).
    """
    text = "".join(current)
    return ends_in_array_separator(text) or (piped and not text.strip())


def _split_commands(command: str, *, windows: bool = False) -> list[tuple[str, bool]]:
    """Split at unquoted ``;``, ``&&``, ``||``, ``|`` and newlines.

    Returns each command with whether a pipe feeds it. Quotes and backslash
    escapes are honoured, so ``grep -n "a\\|b" f`` stays one command, and each
    unquoted ``<``/``>`` operator is marked with ``_OP`` for
    :func:`_without_redirects`. With ``windows`` the escape is PowerShell's
    backtick instead (``gc a`;b.txt`` is one command) and ``\\`` is literal.
    """
    escape = "`" if windows else "\\"
    parts: list[tuple[str, bool]] = []
    current: list[str] = []
    piped = False
    quote = ""
    i = 0
    while i < len(command):
        ch = command[i]
        if quote:
            if ch == escape and quote == '"' and i + 1 < len(command):
                current.append(command[i : i + 2])
                i += 2
                continue
            if ch == quote:
                quote = ""
        elif ch == escape and i + 1 < len(command):
            # A PowerShell backtick before CRLF continues the line: keep both bytes.
            width = 3 if windows and command.startswith("\r\n", i + 1) else 2
            current.append(command[i : i + width])
            i += width
            continue
        elif ch in "'\"":
            quote = ch
        elif ch in "<>" and (operator := _OPERATOR.match(command, i)):
            current.append(_OP + operator.group())
            i = operator.end()
            continue
        elif windows and ch == "\n" and _continues_on_next_line(current, piped):
            current.append(" ")
        elif ch in ";\n" or command.startswith(("&&", "||"), i) or ch == "|":
            parts.append(("".join(current), piped))
            current = []
            piped = ch == "|" and not command.startswith("||", i)
            i += 2 if command.startswith(("&&", "||"), i) else 1
            continue
        current.append(ch)
        i += 1
    parts.append(("".join(current), piped))
    return [(text, was_piped) for text, was_piped in parts if text.strip()]


def _command_lookups(
    cmd: str, args: list[str], roots: tuple[Path, ...], cwd: str | None
) -> list[tuple[str, str]]:
    if cmd == "sed":
        quiet = any(
            a in ("-n", "--quiet", "--silent") or re.fullmatch(r"-[a-zA-Z]*n[a-zA-Z]*", a)
            for a in args
        )
        in_place = any(a.startswith(("-i", "--in-place")) for a in args)
        if not quiet or in_place:
            return []
        operands, given = _operands(cmd, args)
        files = operands if "-e" in given or "--expression" in given else operands[1:]
        return [("read", p) for p in _paths(files, roots, cwd)]
    if cmd in _READ_COMMANDS:
        operands, _ = _operands(cmd, args)
        return [("read", p) for p in _paths(operands, roots, cwd)]
    if cmd == "rg" and "--files" in args:  # lists the files it would search
        operands, _ = _operands(cmd, args)
        return [("list", p) for p in _paths(operands or ["."], roots, cwd)]
    if cmd in _SEARCH_COMMANDS:
        operands, given = _operands("rg" if cmd == "rg" else "grep", args)
        pattern = given.get("-e") or given.get("--regexp")
        if pattern is None:
            if not operands:
                return []
            pattern, operands = operands[0], operands[1:]
        if _SHELL_VAR.search(pattern):
            return []
        target = _search_target(pattern, operands, roots, cwd)
        return [("search", target)] if target else []
    if cmd == "find":
        return _find_lookups(args, roots, cwd)
    if cmd in _LIST_COMMANDS:
        operands, _ = _operands(cmd, args)
        return [("list", p) for p in _paths(operands or ["."], roots, cwd)]
    return []


def _find_lookups(
    args: list[str], roots: tuple[Path, ...], cwd: str | None
) -> list[tuple[str, str]]:
    """``find DIRS -name X`` is keyed as ``"X" in DIRS``; with no name test it lists DIRS."""
    start = next((i for i, a in enumerate(args) if a.startswith("-") or a in ("!", "(")), len(args))
    dirs, expression = args[:start], args[start:]
    names = [value for test, value in zip(expression, expression[1:]) if test in _FIND_NAME_TESTS]
    if not names:
        return [("list", p) for p in _paths(dirs or ["."], roots, cwd)]
    targets = (_search_target(name, dirs, roots, cwd) for name in names)
    return [("list", target) for target in targets if target]


def _operands(cmd: str, args: list[str]) -> tuple[list[str], dict[str, str]]:
    """Split ``args`` into operands and the values of value-taking flags."""
    value_flags = _VALUE_FLAGS.get(cmd, frozenset())
    operands: list[str] = []
    given: dict[str, str] = {}
    words = iter(args)
    for word in words:
        if word.startswith("-") and len(word) > 1:
            name = word.split("=", 1)[0]
            if name in value_flags and "=" not in word:
                given[name] = next(words, "")
            elif "=" in word:
                given[name] = word.split("=", 1)[1]
            continue
        operands.append(word)
    return operands, given
