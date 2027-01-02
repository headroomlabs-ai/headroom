"""Loop detection for Headroom Learn — find repeated tool-call patterns.

A *loop* is the single highest-value pattern for `headroom learn` to catch,
because its token waste scales with the number of repetitions rather than
being a one-time cost. Two loop shapes matter:

1. **Error loops** — the same call fails, the agent retries, it fails again
   (e.g. a wrong path read N times). Every repetition is pure waste.

2. **Re-fetch loops** — a shell command's output is limited or truncated
   (``grep foo | head -50``). When the limit drops what the agent needed, the
   agent re-runs a *variant* of the same command to fetch more (``head -100``,
   a new offset, a narrower pattern). Each call succeeds (``is_error=False``)
   but returns insufficient output, so the loop is invisible to failure-only
   analysis.

This module collapses such variants to a canonical signature, counts the
repetitions, and measures the wasted tokens so the analyzer can (a) surface
loops to the LLM and (b) weight loop-derived recommendations above one-offs.
The analyzer historically ranked recommendations purely by an LLM-guessed
``estimated_tokens_saved`` with a flat confidence — loops had no special
weight at all.
"""

from __future__ import annotations

import hashlib
import json
import ntpath
import posixpath
import re
from dataclasses import dataclass, field

from .models import Recommendation, SessionData, ToolCall

# Upper bound on the signature body kept for fuzzy rule matching. Matches the
# width that ``input_summary`` previously imposed, so the majority-overlap rule
# in ``apply_loop_weighting`` keeps behaving exactly as it did before identity
# stopped going through that truncation.
_SIGNATURE_MATCH_LIMIT = 100

# Minimum repetitions of one signature before it counts as a loop. Three is the
# smallest count that distinguishes a loop ("again, and again") from a one-off
# retry ("that failed once, try once more") — matching the analyzer's existing
# "2+ occurrences or explicit user direction" evidence bar but one stricter so
# a single retry is not mislabeled a loop.
DEFAULT_MIN_OCCURRENCES = 3

# Rough bytes-per-token used to convert measured output sizes into a token
# estimate. The analyzer's digest builder uses the same 4:1 approximation.
_BYTES_PER_TOKEN = 4

# Pagination / output-limiting fragments that vary between re-fetch
# attempts but do NOT change which command is being run. Stripping these is
# what collapses ``grep foo | head -50`` and ``grep foo | head -100`` to one
# signature. Order-independent: applied as a global substitution.
_PAGINATION_PATTERNS = [
    r"\|\s*head\s+-n?\s*\d+",  # | head -50, | head -n 50
    r"\|\s*tail\s+-n?\s*\d+",  # | tail -50
    r"-n\s*\d+",  # -n 50 (git log -n 50, grep -n is rare but harmless here)
    r"--max-count[= ]\d+",  # grep --max-count=50
    r"--lines[= ]\d+",
    r"\bhead\s+-\d+",  # head -50
    r"\b(limit|offset)[= ]\d+",  # LIMIT 50 / offset=100 (sql-ish)
    r"\bLIMIT\s+\d+",
    r"\bOFFSET\s+\d+",
]
_PAGINATION_RE = re.compile("|".join(_PAGINATION_PATTERNS), re.IGNORECASE)

# Collapse any remaining bare integers so e.g. line numbers / byte offsets in
# otherwise identical commands do not split a loop into singletons.
_INT_RE = re.compile(r"\b\d+\b")
# ...except in a word that is a file operand (only path characters, with a
# separator or an extension): there the number says which file, so
# `cat reports/0.txt` and `cat reports/1.txt` are two reads, not one re-fetch.
# A slice such as `.items[:10]` or `(gc a.txt)[0..99]` is not an operand.
_PATH_OPERAND_RE = re.compile(r"""^['"]?[\w.~:@+=,/\\-]+['"]?$""")
_PATH_HINT_RE = re.compile(r"[/\\]|\.[A-Za-z]")

# A shell read whose operands are all absolute reads the same files from any
# directory, so its working directory does not split its group.
_SIMPLE_READ_PROGRAMS = frozenset(
    {"cat", "head", "tail", "nl", "less", "more", "bat", "get-content", "gc", "type"}
)
_SHELL_SYNTAX_RE = re.compile(r"[;|&<>`$()\n]")
# Options of those reads that consume the next word, so a number after one is a
# limit (`tail -n 20`, `gc -TotalCount 5`); any other number is a file (`cat 0`).
_GET_CONTENT_VALUE_OPTIONS = frozenset(
    {"-totalcount", "-head", "-first", "-tail", "-last", "-readcount"}
)
_READ_VALUE_OPTIONS: dict[str, frozenset[str]] = {
    "head": frozenset({"-n", "-c", "--lines", "--bytes"}),
    "tail": frozenset(
        {"-n", "-c", "--lines", "--bytes", "-s", "--sleep-interval", "--pid"}
        | {"--max-unchanged-stats"}
    ),
    "nl": frozenset(
        {"-i", "-l", "-v", "-w", "-b", "-d", "-f", "-h", "-n", "-s"}
        | {"--line-increment", "--join-blank-lines", "--starting-line-number"}
        | {"--number-width", "--body-numbering", "--section-delimiter"}
        | {"--footer-numbering", "--header-numbering", "--number-format", "--number-separator"}
    ),
    "less": frozenset(
        {"-b", "-h", "-j", "-x", "-y", "-z"}
        | {"--buffers", "--max-back-scroll", "--jump-target", "--tabs", "--max-forw-scroll"}
        | {"--window", "--shift"}
    ),
    "more": frozenset({"-n", "--lines"}),
    "bat": frozenset({"-H", "--highlight-line", "--tabs", "--terminal-width"}),
}


@dataclass(frozen=True)
class _Words:
    """How a command's options take values, to tell its limits from its names.

    A value-taking option consumes the next word. A ``limits`` value is a count
    that may collapse (``tail -n 20``); a ``names`` value names something
    (``grep -e 404``) and is kept, as is every operand (``cat 0``, ``grep 404 0``),
    except a script given as the first operand when ``script_first`` is set and
    no ``scripts`` option supplied one (``sed -n 12p a.txt``).
    """

    limits: frozenset[str] = frozenset()
    names: frozenset[str] = frozenset()
    scripts: frozenset[str] = frozenset()
    script_first: bool = False


_GREP_LIMITS = frozenset(
    {"-m", "-A", "-B", "-C", "--max-count", "--after-context", "--before-context", "--context"}
)
_GREP = _Words(
    limits=_GREP_LIMITS,
    names=frozenset(
        {"-e", "-f", "-d", "-D", "--regexp", "--file", "--directories", "--devices"}
        | {"--include", "--exclude", "--exclude-dir", "--exclude-from", "--label"}
    ),
)
_COMMAND_WORDS: dict[str, _Words] = {
    **{
        program: _Words(limits=_READ_VALUE_OPTIONS.get(program, frozenset()))
        for program in _SIMPLE_READ_PROGRAMS
    },
    **dict.fromkeys(("grep", "egrep", "fgrep", "ugrep"), _GREP),
    "rg": _Words(
        limits=_GREP_LIMITS
        | {"-M", "-j", "-d", "--max-columns", "--threads", "--max-depth", "--max-filesize"},
        names=frozenset(
            {"-e", "-f", "-g", "-t", "-T", "-r", "-E", "--regexp", "--file", "--glob", "--iglob"}
            | {"--type", "--type-not", "--replace", "--encoding", "--pre", "--pre-glob"}
            | {"--ignore-file"}
        ),
    ),
    "ag": _Words(
        limits=_GREP_LIMITS | {"--depth"},
        names=frozenset({"-G", "--file-search-regex", "--ignore", "--ignore-dir"}),
    ),
    "sed": _Words(
        limits=frozenset({"-e", "--expression", "-l", "--line-length"}),
        names=frozenset({"-f", "--file"}),
        scripts=frozenset({"-e", "--expression", "-f", "--file"}),
        script_first=True,
    ),
    "ls": _Words(
        limits=frozenset({"-w", "-T", "--width", "--tabsize"}),
        names=frozenset({"-I", "--ignore", "--hide"}),
    ),
    "wc": _Words(),
}
# Words before a command that leave it the same command: `LC_ALL=C cat 0`,
# `sudo -u app cat 0`, `then cat 0`; each lists its options that take a value.
_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_]\w*=")
_COMMAND_WRAPPERS: dict[str, frozenset[str]] = {
    "sudo": frozenset({"-u", "-g", "-C", "-D", "-h", "-p", "-r", "-t", "-U"}),
    "env": frozenset({"-u", "-C", "-S"}),
    "time": frozenset({"-f", "-o"}),
    "nice": frozenset({"-n"}),
    "nohup": frozenset(),
    "command": frozenset(),
    "builtin": frozenset(),
    "exec": frozenset({"-a"}),
    # Shell keywords a command may follow: `if cat 0; then`, `do cat 0`.
    **dict.fromkeys(("{", "!", "if", "elif", "then", "else", "do", "while", "until"), frozenset()),
}
# An operator word ends its command: what follows is another one. A
# parenthesis holds commands of their own (`<(head -n 10 a)`, `$(cat 0)`). A
# redirection does not: it and its target are no operands of the command, but
# the file an input redirection reads is named all the same (`cat <0`).
_OPERATOR_RE = re.compile(r"[|&;<>]+|[()]")
_REDIRECTION_RE = re.compile(r"[0-9]*&?[<>]+[&|]?")
# What ends a `case` arm; the next arm's pattern follows.
_CASE_ARM_ENDS = frozenset({";;", ";&", ";;&"})
_INPUT_REDIRECTION_RE = re.compile(r"[0-9]*<>?")
# Stands in for a numeric file operand while limits are collapsed around it.
_KEPT = "\x00"
# Words of a shell command. Each line break is a word of its own, and so is
# each run of operators and each parenthesis outside quotes, spaced or not:
# `cat 0|head` is `cat 0 | head`. A quoted part, or a character after `\` or a backtick, stays
# in its word (`grep 'a|b'`, `\;`). A lone escape before a line break, or a
# quote that is never closed, is a word by itself. A `#` that starts a word
# starts a comment, one word up to the end of its line. A file descriptor
# written against its redirection stays with it: `2>/dev/null` redirects
# stderr, while `2 >/dev/null` reads a file named 2. As in bash, only ASCII
# digits that fit a descriptor are one; a larger number is a word of its own.
_SHELL_WORD_RE = re.compile(
    r"""(?<![^\s|&;<>()])#[^\n]*|\n|(?<![^\s|&;<>()])[0-9]+[<>][<>&|]?|[|&;<>]+|[()]"""
    r"""|(?:[^\s|&;<>()'"\\`]|[\\`][^\n]|'[^']*'|"(?:[^"\\`]|[\\`][\s\S])*")+"""
    r"""|[\\`'"]"""
)
_DESCRIPTOR_RE = re.compile(r"([0-9]+)([<>].*)")
_MAX_DESCRIPTOR = 2**31 - 1
# A line ending in one of these continues on the next (`\` in sh, a backtick in PowerShell).
_LINE_CONTINUATIONS = frozenset({"\\", "`"})
_ABSOLUTE_RE = re.compile(r"^(?:[/~]|[A-Za-z]:[\\/]|\\\\)")
_WINDOWS_DIR_RE = re.compile(r"^(?:[A-Za-z]:|\\\\)")
# A path from the root of the current drive (`/notes.txt`, `\notes.txt`): on
# Windows it names a file only together with the drive the call ran on.
_ROOT_RELATIVE_RE = re.compile(r"^[/\\](?![/\\])")

# A loop's digest line shows its sample input cut to this many chars and its
# first _DIGEST_MAX_INDICES message indices beside its full repeat count.
_SAMPLE_INPUT_CHARS = 120
_DIGEST_MAX_INDICES = 20


@dataclass
class LoopPattern:
    """A repeated tool-call pattern detected within a session.

    ``wasted_tokens`` is a *measured* lower bound (from real output sizes),
    not an LLM guess — for an N-occurrence loop it counts the N-1 redundant
    repetitions, since the first call is legitimate work.
    """

    tool: str
    signature: str  # Canonical, variant-collapsed signature
    sample_input: str  # A human-readable example of the looped call
    count: int
    is_error_loop: bool
    wasted_tokens: int
    msg_indices: list[int] = field(default_factory=list)

    @property
    def kind(self) -> str:
        return "error-loop" if self.is_error_loop else "refetch-loop"


# Input fields that identify a call, per tool. ``ToolCall.input_summary`` reads
# the same fields but is a *display* helper — it cuts Bash commands at 100 chars
# and renders any tool missing from this table as ``str(input_data)[:80]``. Two
# distinct calls sharing a long prefix survive that truncation as equal strings,
# so identity is taken from the untruncated input here instead.
#
# Because identity no longer reads ``input_summary``, a field that distinguishes
# two calls has to be named here to count — adding one to the summary alone
# changes the display and leaves the grouping merged.
#
# Adding a *second* field to a tool listed here also moves it to the structured
# identity form in ``_identity_input``, which ``_PAGINATION_RE`` below is not
# written against — so a second field on ``bash``/``shell`` would stop
# re-fetch variants of one command collapsing.
_IDENTITY_FIELDS: dict[str, tuple[str, ...]] = {
    "bash": ("command",),
    "shell": ("command",),
    "read": ("file_path",),
    # A search is identified by pattern *and* path: the same pattern swept
    # across three service directories is three searches, not a loop. #3455
    # pins this on the display side; identity has to agree or one undoes the
    # other depending on merge order.
    "grep": ("pattern", "path"),
    "glob": ("pattern", "path"),
    "edit": ("file_path",),
    "write": ("file_path",),
}


def _identity_input(tc: ToolCall) -> str:
    """Render a tool call's input in full, for identity comparison.

    Falls back to the whole input mapping — key-sorted so ordering cannot split
    a group — rather than to a truncated ``repr``. The fallback also covers a
    tool that *is* in :data:`_IDENTITY_FIELDS` but carries none of its fields:
    ``normalize_tool_name`` maps provider tools onto the builtin names without
    normalizing their input schema, and an empty identity would collapse every
    such call into one loop — the merge this function exists to prevent.
    """
    data = tc.input_data if isinstance(tc.input_data, dict) else {}
    fields = _IDENTITY_FIELDS.get(tc.name.lower())
    if fields is not None:
        parts = [str(data.get(field, "")) for field in fields]
        if any(parts):
            # A lone field is already unambiguous, and leaving it bare is what
            # the shell pagination normalization below matches against. Two or
            # more have to carry their own boundaries: joined on a space,
            # ("error in src", "logs") and ("error", "in src logs") are two
            # different searches rendering one string — and so one phantom loop.
            # Escaping stays off: ``\u00e9`` would reach _signature_tokens as a
            # token no recommendation can contain, diluting the majority overlap
            # apply_loop_weighting needs to credit the loop.
            return parts[0] if len(parts) == 1 else json.dumps(parts, ensure_ascii=False)
    try:
        return json.dumps(tc.input_data, sort_keys=True, default=repr, ensure_ascii=False)
    except TypeError:
        # Unorderable keys — not reachable from parsed JSON, but identity is
        # derived from files the user did not write, so it must not raise.
        return str(tc.input_data)


def _canonical_signature(tc: ToolCall) -> str:
    """Collapse a tool call to a signature stable across re-fetch variants.

    For shell commands this strips pagination/limit fragments and bare
    integers so output-limit variants of the same command map together.
    For other tools the identity input is normalized on whitespace only.
    """
    raw = _identity_input(tc).strip()
    if tc.name.lower() in ("bash", "shell"):
        # Newlines stay words, so a read's operands end with its command line.
        words = _shell_words(raw)
        kept = _named_word_indices(words)
        # Hide names from the limit patterns (`cat -n 0.txt` reads `0.txt`).
        raw = " ".join(_placeholder(i) if i in kept else w for i, w in enumerate(words))
        raw = _PAGINATION_RE.sub(" ", raw)
        raw = " ".join(
            word if _is_path_operand(word) else _INT_RE.sub("N", word) for word in raw.split()
        )
        for i in kept:
            raw = raw.replace(_placeholder(i), words[i])
    # ``" ".join(split())`` collapses whitespace runs and strips, identically to
    # ``re.sub(r"\s+", " ", raw).strip()`` but without the regex engine walking the
    # whole input — the dominant cost now that the signature is the untruncated one.
    raw = " ".join(raw.split()).lower()
    return f"{tc.name.lower()}::{raw}"


def _shell_words(text: str) -> list[str]:
    """The words of shell ``text`` (see ``_SHELL_WORD_RE``)."""
    words: list[str] = []
    for word in _SHELL_WORD_RE.findall(text):
        descriptor = _DESCRIPTOR_RE.fullmatch(word) if word[:1].isdigit() else None
        # Bash takes `202601020000>` as the file `202601020000` and `>`.
        if descriptor and (len(descriptor[1]) > 10 or int(descriptor[1]) > _MAX_DESCRIPTOR):
            words.extend(descriptor.groups())
        else:
            words.append(word)
    return words


def _placeholder(index: int) -> str:
    """A digit-free stand-in for word ``index``, which no limit pattern can match."""
    return _KEPT + "".join(chr(ord("a") + int(d)) for d in str(index)) + _KEPT


def _command_name(word: str) -> str:
    """``word`` as a program name: no quotes, directory or ``.exe``, lower case."""
    return re.split(r"[\\/]", word.strip("'\""))[-1].lower().removesuffix(".exe")


def _commands(words: list[str]) -> list[list[int]]:
    """The indices of each command's words, split at operators and line ends.

    A line ending in a continuation (``\\`` in sh, a backtick in PowerShell)
    goes on with the same command; the continuation is not one of its words.
    An operator word ends its command and belongs to none, except a
    redirection: the command goes on past it and its target. A parenthesis
    holds commands of their own, and the command it sits in goes on after it:
    in ``grep x <(gzip -cd a.gz) b.log``, ``b.log`` is grep's. A ``case``
    pattern, with its ``(`` and ``)``, is no command, and a comment is no word.
    """
    commands: list[list[int]] = []
    current: list[int] = []
    enclosing: list[list[int]] = []
    open_cases = 0
    in_pattern = False
    for i, word in enumerate(words):
        if word.startswith("#"):
            continue
        if word == "\n" and i and words[i - 1] in _LINE_CONTINUATIONS:
            continue
        if word in _LINE_CONTINUATIONS and words[i + 1 : i + 2] == ["\n"]:
            continue
        if in_pattern:
            # `daily)`, `(daily)` or `a|b)`: the arm's command starts after `)`.
            if word == "esac":
                open_cases -= 1
            in_pattern = word not in (")", "esac")
            continue
        if word == "in" and len(current) == 2 and words[current[0]] == "case":
            commands.append(current)
            current = []
            open_cases += 1
            in_pattern = True
            continue
        if open_cases and (word in _CASE_ARM_ENDS or (word == "esac" and not current)):
            if current:
                commands.append(current)
            current = []
            if word == "esac":
                open_cases -= 1
            in_pattern = word != "esac"
            continue
        if _REDIRECTION_RE.fullmatch(word) or _redirection_target(words, i - 1):
            continue
        if word == "(":
            enclosing.append(current)
            current = []
            continue
        if word == ")":
            if current:
                commands.append(current)
            current = enclosing.pop() if enclosing else []
            continue
        if word != "\n" and not _OPERATOR_RE.fullmatch(word):
            current.append(i)
            continue
        if current:
            commands.append(current)
        current = []
    # A `(` that is never closed leaves the commands it interrupted unfinished.
    commands.extend(command for command in (*enclosing, current) if command)
    return commands


def _program_at(words: list[str], command: list[int]) -> int | None:
    """Where in ``command`` its program is, past assignments and wrappers like ``sudo``."""
    position = 0
    while position < len(command):
        word = words[command[position]]
        if _ASSIGNMENT_RE.match(word):
            position += 1
            continue
        wrapper_options = _COMMAND_WRAPPERS.get(_command_name(word))
        if wrapper_options is None:
            return position
        position += 1
        while position < len(command) and words[command[position]].startswith("-"):
            position += 2 if words[command[position]] in wrapper_options else 1
    return None


def _value_option(program: str, spec: _Words, word: str) -> tuple[str, bool] | None:
    """The option in ``word`` that takes a value, and whether the value is the next word.

    ``--name=value`` and ``-xVALUE`` carry their value. Short options written
    together are read in order, and the first that takes a value takes the rest
    of the word: ``-bn`` is ``-b n`` (nl). Only when it is the last letter does
    it take the next word: ``-qn 10``.
    """
    value_options = spec.limits | spec.names
    name, equals, _ = word.partition("=")
    if equals:
        return (name, False) if name in value_options else None
    if word in value_options:
        return word, True
    if program in _SIMPLE_READ_PROGRAMS and word.lower() in _GET_CONTENT_VALUE_OPTIONS:
        return word.lower(), True
    if word.startswith("--"):
        return None
    for position, letter in enumerate(word[1:], start=1):
        if f"-{letter}" in value_options:
            return f"-{letter}", position == len(word) - 1
        if not letter.isalpha():
            return None
    return None


def _command_operands(words: list[str], command: list[int]) -> tuple[str | None, list[int]]:
    """A known command's program and the indices of its words that name things.

    Those are its operands and the values of its naming options; [] for a
    command it does not know. An option that takes a value consumes the next
    word whatever it is (``nl -s --`` uses ``--`` as its separator). Otherwise
    ``--`` ends the options: after it every word is an operand (``head -- -n 0``
    reads ``-n`` and ``0``).
    """
    position = _program_at(words, command)
    if position is None:
        return None, []
    program = _command_name(words[command[position]])
    spec = _COMMAND_WORDS.get(program)
    if spec is None:
        return program, []
    kept: list[int] = []
    options_ended = False
    value: str | None = None
    script_due = spec.script_first
    for i in command[position + 1 :]:
        word = words[i].strip("'\"")
        if not word:
            continue
        if not options_ended:
            if value is not None:
                if value == "name":
                    kept.append(i)
                value = None
                continue
            if word == "--":
                options_ended = True
                continue
            if word.startswith("-"):
                found = _value_option(program, spec, word)
                if found is not None:
                    option, value_is_next = found
                    script_due = script_due and option not in spec.scripts
                    if value_is_next:
                        value = "name" if option in spec.names else "limit"
                    elif option in spec.names:
                        kept.append(i)
                continue
        if script_due:
            script_due = False
            continue
        kept.append(i)
    return program, kept


def _named_word_indices(words: list[str]) -> set[int]:
    """Indices of the words that say what each known command reads or seeks.

    They are kept as written, whatever they look like: a bare number
    (``cat 0``, ``grep 404 log``) would collapse, a name like an option
    (``head -- -n 0``) or one after a flag (``cat -n 0.txt``) would be stripped
    as a ``-n N`` limit. The file an input redirection reads is kept for any
    command (``cat <0``), and so is which descriptor a redirection moves
    (``2>``, ``2>&1``): ``1>/dev/null`` is not ``2>/dev/null``. Other numbers
    in commands Learn does not know still collapse.
    """
    named = {i for command in _commands(words) for i in _command_operands(words, command)[1]}
    for i, word in enumerate(words):
        if not _REDIRECTION_RE.fullmatch(word):
            continue
        if word[0].isdigit():
            named.add(i)
        targeted = _redirection_target(words, i)
        if targeted and (_INPUT_REDIRECTION_RE.fullmatch(word) or word.endswith("&")):
            named.add(i + 1)
    return named


def _redirection_target(words: list[str], at: int) -> bool:
    """Whether ``words[at]`` is a redirection followed by its target."""
    return (
        0 <= at < len(words) - 1
        and bool(_REDIRECTION_RE.fullmatch(words[at]))
        and words[at + 1] != "\n"
        and not _OPERATOR_RE.fullmatch(words[at + 1])
    )


def _is_path_operand(word: str) -> bool:
    return bool(_PATH_OPERAND_RE.match(word) and _PATH_HINT_RE.search(word))


def _grouping_identity(tc: ToolCall, signature: str, session_cwd: str | None = "") -> str:
    """``signature`` plus where a shell call ran, for grouping only.

    Codex records a ``workdir`` with each shell call: ``cat a.txt`` in two
    directories reads two files. A relative ``workdir`` is taken from the
    session's directory, and one that is the session's directory (or none)
    adds nothing, so every spelling of it groups together, as calls that
    record no directory always have. A read of absolute paths ignores it, but
    a Windows read from the drive root (``Get-Content /notes.txt``) keeps the
    drive it ran on. The directory stays out of the stored signature, whose
    tokens :func:`apply_loop_weighting` matches against recommendations.
    """
    if tc.name.lower() not in ("bash", "shell") or not isinstance(tc.input_data, dict):
        return signature
    command = tc.input_data.get("command")
    workdir = tc.input_data.get("workdir")
    paths = _absolute_read_paths(command) if isinstance(command, str) else None
    if paths is not None:
        if not any(_ROOT_RELATIVE_RE.match(path) for path in paths):
            return signature
        # Off Windows `/notes.txt` is absolute, but a leading `\` is an escape
        # (`cat \[slug\]/page.tsx`): that read is relative to its directory.
        drive = _call_drive(workdir, session_cwd)
        if drive is not None:
            return f"{signature}\x00{drive}"
        if not any(path.startswith("\\") for path in paths):
            return signature
    where = _call_directory(workdir, session_cwd)
    return signature if where is None else f"{signature}\x00{where}"


def _absolute_read_paths(command: str) -> list[str] | None:
    """The paths of ``command`` if it is one plain read (``cat``, ``Get-Content`` ...)
    of absolute paths or paths from a drive root; None otherwise."""
    if _SHELL_SYNTAX_RE.search(command):
        return None
    words = _shell_words(command)
    program, operands = _command_operands(words, list(range(len(words))))
    paths = [words[i].strip("'\"") for i in operands]
    if program not in _SIMPLE_READ_PROGRAMS or not paths:
        return None
    if all(_ABSOLUTE_RE.match(path) or _ROOT_RELATIVE_RE.match(path) for path in paths):
        return paths
    return None


def _resolved_directory(workdir: object, session_cwd: str | None) -> str | None:
    """Where a call ran, normalized: its ``workdir`` from the session's directory."""
    base = session_cwd.strip() if isinstance(session_cwd, str) and session_cwd.strip() else None
    if not isinstance(workdir, str) or not workdir.strip():
        return None if base is None else _normalize_directory(base)
    where = workdir.strip()
    if base is not None and _WINDOWS_DIR_RE.match(base):
        # A Windows `workdir` from the drive root (`/repo`) is on the session's drive.
        if not _ABSOLUTE_RE.match(where) or _ROOT_RELATIVE_RE.match(where):
            where = ntpath.join(base, where)
    elif base is not None and not _ABSOLUTE_RE.match(where):
        where = posixpath.join(base, where)
    return _normalize_directory(where)


def _call_directory(workdir: object, session_cwd: str | None) -> str | None:
    """Where a call ran, normalized; None when that is where its session started."""
    if not isinstance(workdir, str) or not workdir.strip():
        return None
    where = _resolved_directory(workdir, session_cwd)
    base = _resolved_directory(None, session_cwd)
    return None if where == base else where


def _call_drive(workdir: object, session_cwd: str | None) -> str | None:
    """The Windows drive (or share) a call ran on; None off Windows or when unknown."""
    where = _resolved_directory(workdir, session_cwd)
    if where is None or not _WINDOWS_DIR_RE.match(where):
        return None
    return ntpath.splitdrive(where)[0]


def _normalize_directory(path: str) -> str:
    """``path`` without ``.``/``..``/trailing separators; Windows paths ignore case."""
    if _WINDOWS_DIR_RE.match(path):
        return ntpath.normpath(path).casefold()
    return posixpath.normpath(path)


def _group_key(signature: str) -> str:
    """Fixed-size grouping key for a canonical signature.

    The signature is lossless, so it can be as large as the tool input itself.
    Hashing keeps the grouping tables bounded regardless of input size; the
    digest is never surfaced, only used to bucket identical signatures.
    """
    return hashlib.blake2b(signature.encode("utf-8", "replace"), digest_size=16).hexdigest()


def _fuzzy_signature(signature: str) -> str:
    """Bounded form of a canonical signature, for fuzzy rule matching.

    ``LoopPattern.signature`` is consumed only by :func:`_signature_tokens`,
    which requires a *majority* of its tokens to appear in a recommendation. An
    unbounded signature would put that threshold out of reach for large inputs
    and silently strip real loops of their measured-waste boost, so the stored
    value is capped. Identity still comes from the full signature above.
    """
    name, sep, body = signature.partition("::")
    return f"{name}{sep}{body[:_SIGNATURE_MATCH_LIMIT]}"


def _tokens(tc: ToolCall) -> int:
    """Token estimate for a single call's output."""
    nbytes = tc.output_bytes or len(tc.output)
    return nbytes // _BYTES_PER_TOKEN


def _without_replays(calls: list[ToolCall], seen: set[str]) -> list[ToolCall]:
    """Drop calls whose ``tool_call_id`` is already in ``seen``, recording the rest.

    ``seen`` is mutated, so the caller chooses the scope a replay is judged
    against: a fresh set collapses a transcript's own repeated turns, while a
    set carried across sessions suppresses a resume's replay of earlier ones.
    An id-less call is always kept — nothing identifies it as a replay.
    """
    kept: list[ToolCall] = []
    for call in calls:
        if call.tool_call_id:
            if call.tool_call_id in seen:
                continue
            seen.add(call.tool_call_id)
        kept.append(call)
    return kept


def detect_loops(
    sessions: list[SessionData],
    *,
    min_occurrences: int = DEFAULT_MIN_OCCURRENCES,
) -> list[LoopPattern]:
    """Detect repeated tool-call patterns across sessions.

    Calls are grouped by canonical signature *within each session* (a loop is
    a within-conversation phenomenon; the same command in two unrelated
    sessions is not a loop). Groups meeting ``min_occurrences`` become
    ``LoopPattern`` results, sorted by measured wasted tokens descending.

    A call is counted once per ``tool_call_id``. A resumed conversation can be
    written as a fresh transcript that replays earlier turns, which presents the
    same provider-assigned call to the scanner more than once; without this the
    replayed turns would inflate the loop. Calls carrying no id are always
    counted, since nothing identifies them as replays.

    This makes ``tool_call_id`` uniqueness a scanner contract: an id must be
    unique across sessions, not just within one, or two unrelated sessions look
    like one replayed twice. Scanners that synthesize ids scope them by session
    (see ``GeminiPlugin`` and ``OpenCodePlugin``).

    Dedup runs *before* the threshold, twice over. A session is screened on its
    distinct calls, because the question the threshold asks — did this
    conversation repeat itself? — is not answered by one call written into the
    transcript three times. Only then are its calls merged, deduped again
    against the calls already collected for that signature so a resume that
    replays an earlier session adds only what is new. Screening the raw group
    instead would let three sessions that each merely replayed one call
    contribute one real call apiece and clear the bar together, reporting a loop
    no conversation ran.
    """
    groups: dict[str, list[ToolCall]] = {}
    signatures: dict[str, str] = {}
    seen_ids: dict[str, set[str]] = {}
    for session in sessions:
        per_session: dict[str, list[ToolCall]] = {}
        for tc in session.tool_calls:
            sig = _canonical_signature(tc)
            key = _group_key(_grouping_identity(tc, sig, session.cwd))
            signatures.setdefault(key, sig)
            per_session.setdefault(key, []).append(tc)
        # Merge each session's qualifying groups into the global view keyed by
        # signature so cross-session recurrence of the SAME loop accumulates.
        for key, calls in per_session.items():
            distinct = _without_replays(calls, set())
            if len(distinct) < min_occurrences:
                continue
            bucket = groups.setdefault(key, [])
            bucket.extend(_without_replays(distinct, seen_ids.setdefault(key, set())))

    loops: list[LoopPattern] = []
    for key, calls in groups.items():
        # No post-merge threshold re-check: every group here was seeded by a
        # session that cleared the bar on its own distinct calls, and merging
        # only ever adds.
        count = len(calls)
        is_error_loop = sum(1 for c in calls if c.is_error) >= (count / 2)
        if is_error_loop:
            # Every repetition of a failing call is waste — including the first,
            # since with upfront knowledge it would never have run.
            wasted = sum(_tokens(c) for c in calls)
        else:
            # Re-fetch loop: the first call is legitimate; the N-1 follow-ups
            # are the redundant re-fetches the output truncation provoked.
            per_call = sorted((_tokens(c) for c in calls), reverse=True)
            wasted = sum(per_call[1:])
        loops.append(
            LoopPattern(
                tool=calls[0].name,
                signature=_fuzzy_signature(signatures[key]),
                sample_input=calls[0].input_summary[:_SAMPLE_INPUT_CHARS],
                count=count,
                is_error_loop=is_error_loop,
                wasted_tokens=wasted,
                msg_indices=sorted(c.msg_index for c in calls),
            )
        )

    loops.sort(key=lambda lp: lp.wasted_tokens, reverse=True)
    return loops


def format_loops_for_digest(loops: list[LoopPattern], max_chars: int | None = None) -> str:
    """Render detected loops as a high-priority digest section for the LLM.

    Loops are rendered in the given order (detect_loops sorts them costliest
    first). With *max_chars*, rendering stops at the first loop that would
    take the section past that many chars, so the costliest ones are kept.

    Returns "" when there are no loops, or none fits, so the digest is
    unchanged in the common case.
    """
    if not loops:
        return ""
    header = [
        "=== Detected Loops (HIGHEST PRIORITY) ===",
        (
            "These tool-call patterns REPEATED within a session — the most "
            "expensive kind of waste, since cost scales with repetition. A rule "
            "that prevents a loop is worth far more than one that prevents a "
            "one-off error. Emit a guardrail for EACH loop below and set its "
            "estimated_tokens_saved to at least the measured wasted tokens shown."
        ),
        "",
    ]
    used = sum(len(ln) + 1 for ln in header)  # each line plus its newline
    entries: list[str] = []
    for lp in loops:
        entry = (
            f'- [{lp.kind}] {lp.tool}: "{lp.sample_input[:_SAMPLE_INPUT_CHARS]}" '
            f"repeated {lp.count}x, ~{lp.wasted_tokens:,} tokens wasted "
            f"(messages {lp.msg_indices[:_DIGEST_MAX_INDICES]})"
        )
        used += len(entry) + 1
        if max_chars is not None and used > max_chars:
            break
        entries.append(entry)
    if not entries:
        return ""
    return "\n".join([*header, *entries, ""])


def _signature_tokens(signature: str) -> set[str]:
    """Word tokens from a canonical signature, for fuzzy rule matching."""
    body = signature.split("::", 1)[-1]
    return {t for t in re.split(r"[^a-z0-9]+", body) if len(t) > 2}


def apply_loop_weighting(recommendations: list[Recommendation], loops: list[LoopPattern]) -> None:
    """Boost recommendations that address a detected loop, in place.

    The analyzer ranks recommendations by ``estimated_tokens_saved`` (an LLM
    guess). For a recommendation whose text overlaps a detected loop's
    signature, we raise that figure to at least the loop's *measured* wasted
    tokens and tag it as loop-derived. Because measured loop waste aggregates
    many repetitions, this reliably lifts loop guardrails above one-off rules
    without trusting the LLM to have weighted them correctly.
    """
    if not loops:
        return
    for rec in recommendations:
        haystack = f"{rec.section} {rec.content}".lower()
        best: LoopPattern | None = None
        for lp in loops:
            sig_tokens = _signature_tokens(lp.signature)
            if not sig_tokens:
                continue
            overlap = sum(1 for t in sig_tokens if t in haystack)
            # Require a majority of the signature's salient tokens to appear so
            # we don't over-credit a generic rule.
            if overlap >= max(1, (len(sig_tokens) + 1) // 2):
                if best is None or lp.wasted_tokens > best.wasted_tokens:
                    best = lp
        if best is not None:
            rec.estimated_tokens_saved = max(rec.estimated_tokens_saved, best.wasted_tokens)
            rec.is_loop_guardrail = True
            rec.loop_occurrences = best.count
