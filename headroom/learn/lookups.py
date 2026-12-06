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

A "session" is one transcript, so a subagent's transcript counts as its own
session; the default threshold of three sessions keeps a single conversation
and its helpers from clearing it alone.
"""

from __future__ import annotations

import re
import shlex
import statistics
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .models import SessionData, ToolCall

# Sessions a lookup must appear in before it counts as rediscovery. Three, as
# for loops: two sessions touching one central file is ordinary, three is a
# pattern a map would have saved.
DEFAULT_MIN_SESSIONS = 3

# Bytes per token, as in the digest builder and loops.py.
_BYTES_PER_TOKEN = 4

# The agent's own scratch files (background task output, temp copies) live
# here; looking at them again is not rediscovering the project.
_SCRATCH_DIRS = ("/tmp/", "/private/tmp/", "/var/folders/", "/dev/")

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
    "grep": frozenset({"-e", "-f", "-m", "-A", "-B", "-C", "--include", "--exclude"}),
    "rg": frozenset(
        {"-e", "-f", "-m", "-A", "-B", "-C", "-g", "-t", "-T", "-M", "--glob", "--type"}
    ),
    "sed": frozenset({"-e", "-f", "--expression", "--file"}),
}

# Stdout sent to a file (`> f`, `>> f`, `a>f`, `&> f`), not stderr alone
# (`2>/dev/null`, `2>&1`) or an arrow in a pattern (`->`, `=>`): the command
# writes rather than shows, so it is no lookup.
_WRITES_STDOUT = re.compile(r"(?:^|[^0-9>=-])>")
_REDIRECT = re.compile(r"^(\d*>>?&?|&>>?|<)(.*)$")
_HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
_ENV_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


@dataclass
class RepeatedLookup:
    """One file, search or listing that recurred across sessions."""

    kind: str  # "read" | "search" | "list"
    target: str  # a path, or `"pattern" in path`
    sessions: int  # distinct sessions it appears in
    calls: int
    tokens: int  # measured output tokens, summed over every call


@dataclass
class Orientation:
    """What sessions spend before their first edit."""

    sessions: int  # sessions that made at least one edit
    median_calls: float  # tool calls before the first edit
    token_share: float  # share of those sessions' output tokens before the first edit


def lookup_keys(tc: ToolCall, roots: tuple[Path, ...] = ()) -> list[tuple[str, str]]:
    """The (kind, target) lookups one tool call made; [] for anything else.

    Paths under one of ``roots`` (the project and its worktrees) are made
    relative to it, so ``Read /repo/a.py`` and ``cat a.py`` share a key.
    """
    data = tc.input_data if isinstance(tc.input_data, dict) else {}
    name = tc.name.lower()
    if name in ("bash", "shell"):
        command = data.get("command")
        return _shell_lookups(command, roots) if isinstance(command, str) else []
    if name == "read":
        path = next((data[k] for k in ("file_path", "path", "absolute_path") if data.get(k)), "")
        return [("read", _relative(str(path), roots))] if path else []
    if name == "grep" and data.get("pattern"):
        return [
            ("search", _search_target(str(data["pattern"]), [str(data.get("path") or ".")], roots))
        ]
    if name == "glob" and data.get("pattern"):
        return [
            ("list", _search_target(str(data["pattern"]), [str(data.get("path") or ".")], roots))
        ]
    if name == "ls":
        return [("list", _relative(str(data.get("path") or "."), roots))]
    return []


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
    in_sessions: dict[tuple[str, str], set[int]] = {}
    for index, session in enumerate(sessions):
        for tc in session.tool_calls:
            if tc.tool_call_id:
                if tc.tool_call_id in seen_ids:
                    continue
                seen_ids.add(tc.tool_call_id)
            keys = [k for k in lookup_keys(tc, roots) if not _is_scratch(k[1])]
            if not keys:
                continue
            share = _tokens(tc) // len(keys)
            for key in keys:
                entry = found.setdefault(key, RepeatedLookup(key[0], key[1], 0, 0, 0))
                entry.calls += 1
                entry.tokens += share
                in_sessions.setdefault(key, set()).add(index)
    repeated = []
    for key, entry in found.items():
        entry.sessions = len(in_sessions[key])
        if entry.sessions >= min_sessions:
            repeated.append(entry)
    repeated.sort(key=lambda r: (r.tokens, r.sessions), reverse=True)
    return repeated


def measure_orientation(sessions: list[SessionData]) -> Orientation | None:
    """Calls and output tokens before the first edit, over sessions that edited.

    Returns None when no session made an edit (nothing to measure against).
    """
    calls_before: list[int] = []
    tokens_before = tokens_total = 0
    for session in sessions:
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


def _is_scratch(target: str) -> bool:
    """A shell variable, or the agent's own temp output: nothing a map can name."""
    return "$" in target or target.startswith(_SCRATCH_DIRS)


def _tokens(tc: ToolCall) -> int:
    return (tc.output_bytes or len(tc.output)) // _BYTES_PER_TOKEN


def _relative(path: str, roots: tuple[Path, ...]) -> str:
    """``path`` relative to the first root it sits under, else as given."""
    for root in roots:
        try:
            rel = PurePosixPath(path).relative_to(PurePosixPath(root.as_posix()))
        except ValueError:
            continue
        return str(rel) if str(rel) != "." else "."
    return path[2:] if path.startswith("./") else path


def _search_target(pattern: str, paths: list[str], roots: tuple[Path, ...]) -> str:
    where = ", ".join(_relative(p, roots) for p in paths) or "."
    return f'"{pattern}" in {where}'


def _shell_lookups(command: str, roots: tuple[Path, ...]) -> list[tuple[str, str]]:
    keys: list[tuple[str, str]] = []
    for segment, piped in _split_commands(_strip_heredocs(command)):
        # A pipeline's later commands only filter what its first one produced.
        if piped or _WRITES_STDOUT.search(segment):
            continue
        try:
            words = shlex.split(segment)
        except ValueError:
            continue
        while words and _ENV_ASSIGNMENT.match(words[0]):
            words = words[1:]
        words = _without_redirects(words)
        if words:
            keys.extend(_command_lookups(PurePosixPath(words[0]).name, words[1:], roots))
    return keys


def _without_redirects(words: list[str]) -> list[str]:
    """Drop redirections (``2>/dev/null``, ``2> err``, ``< in``) and their targets."""
    kept: list[str] = []
    skip_next = False
    for word in words:
        if skip_next:
            skip_next = False
            continue
        match = _REDIRECT.match(word)
        if match:
            skip_next = not match.group(2)
            continue
        kept.append(word)
    return kept


def _strip_heredocs(command: str) -> str:
    """``command`` without heredoc bodies: their lines are data, not commands."""
    out: list[str] = []
    delimiter: str | None = None
    for line in command.split("\n"):
        if delimiter is not None:
            if line.strip() == delimiter:
                delimiter = None
            continue
        out.append(line)
        match = _HEREDOC.search(line)
        if match:
            delimiter = match.group(2)
    return "\n".join(out)


def _split_commands(command: str) -> list[tuple[str, bool]]:
    """Split at unquoted ``;``, ``&&``, ``||``, ``|`` and newlines.

    Returns each command with whether a pipe feeds it. Quotes and backslash
    escapes are honoured, so ``grep -n "a\\|b" f`` stays one command.
    """
    parts: list[tuple[str, bool]] = []
    current: list[str] = []
    piped = False
    quote = ""
    i = 0
    while i < len(command):
        ch = command[i]
        if quote:
            if ch == "\\" and quote == '"' and i + 1 < len(command):
                current.append(command[i : i + 2])
                i += 2
                continue
            if ch == quote:
                quote = ""
        elif ch == "\\" and i + 1 < len(command):
            current.append(command[i : i + 2])
            i += 2
            continue
        elif ch in "'\"":
            quote = ch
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


def _command_lookups(cmd: str, args: list[str], roots: tuple[Path, ...]) -> list[tuple[str, str]]:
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
        return [("read", _relative(f, roots)) for f in files]
    if cmd in _READ_COMMANDS:
        operands, _ = _operands(cmd, args)
        return [("read", _relative(f, roots)) for f in operands]
    if cmd in _SEARCH_COMMANDS:
        operands, given = _operands("rg" if cmd == "rg" else "grep", args)
        pattern = given.get("-e") or given.get("--regexp")
        if pattern is None:
            if not operands:
                return []
            pattern, operands = operands[0], operands[1:]
        return [("search", _search_target(pattern, operands, roots))]
    if cmd in _LIST_COMMANDS:
        operands, _ = _operands(cmd, args)
        if cmd == "find":
            operands = operands[
                : next((i for i, a in enumerate(operands) if a in ("!", "(")), len(operands))
            ]
        return [("list", _relative(p, roots)) for p in operands or ["."]]
    return []


def _operands(cmd: str, args: list[str]) -> tuple[list[str], dict[str, str]]:
    """Split ``args`` into operands and the values of value-taking flags.

    For ``find`` the expression (``-name x``, ``-type f``) starts at its first
    flag, so everything from there is dropped.
    """
    value_flags = _VALUE_FLAGS.get(cmd, frozenset())
    operands: list[str] = []
    given: dict[str, str] = {}
    words = iter(args)
    for word in words:
        if word.startswith("-") and len(word) > 1:
            if cmd == "find":
                break
            name = word.split("=", 1)[0]
            if name in value_flags and "=" not in word:
                given[name] = next(words, "")
            elif "=" in word:
                given[name] = word.split("=", 1)[1]
            continue
        operands.append(word)
    return operands, given
