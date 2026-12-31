"""Codex transcript audit — read-pattern analysis for shell-based clients.

Codex has no structured Read tool: it reads files through shell commands
(``cat``, ``sed -n 'a,bp'``, ``head``/``tail``, ``nl``). This module
classifies ``exec_command`` and ``shell_command`` calls in Codex session transcripts
(``~/.codex/sessions/**/*.jsonl``) and measures the read pattern so the
read-maturation mechanism can be sized for Codex workloads.

Findings on the development corpus (2026-06-10, 144 sessions, 50MB of
tool output): reads are 51.9% of output bytes, 66% of reads are partial
slices, 55% of reads target an already-read path, and hot files are read
hundreds of times per corpus — the "slice grinder" profile. 78% of read
outputs clear the 2KB maturation floor.
"""

from __future__ import annotations

import json
import os
import re
import shlex
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Programs whose output is file content.
_READ_PROGS = frozenset({"cat", "sed", "head", "tail", "nl", "bat", "more"})
_SEARCH_PROGS = frozenset({"rg", "grep", "ugrep", "ag", "fd", "find"})
_BUILD_PROGS = frozenset({"python", "python3", "pytest", "cargo", "npm", "make", "uv", "ruff"})
_RANGE_RE = re.compile(r"^\d+([,:-]\d+)?p?$")
_PATCH_FILE_RE = re.compile(r"^\*\*\* (?:Add|Update|Delete) File: (.+)$", re.MULTILINE)
_REDIRECT_RE = re.compile(r"(?:^|\s)>>?\s*([^\s;&|]+)")

MATURE_FLOOR = 2048  # ReadMaturationConfig.min_size_bytes


@dataclass
class CodexAuditReport:
    """Aggregated Codex read-pattern results."""

    sessions: int = 0
    exec_calls: int = 0
    calls_by_category: dict[str, int] = field(default_factory=dict)
    bytes_by_category: dict[str, int] = field(default_factory=dict)
    total_output_bytes: int = 0
    read_calls: int = 0
    read_bytes: int = 0
    reads_partial: int = 0
    rereads_same_path: int = 0
    distinct_files_read: int = 0
    reads_over_floor: int = 0
    read_size_p50: int = 0
    read_size_p90: int = 0
    top_reread_files: list[tuple[str, int]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _resolve_path(path: str | None, workdir: str = "") -> str | None:
    if not path:
        return None
    p = path.strip().strip("'\"")
    if not p or p in {"-", "&1", "&2"}:
        return None
    if workdir and not p.startswith("/"):
        return f"{workdir.rstrip('/')}/{p}"
    return p


def _path_candidates(tokens: list[str]) -> list[str]:
    return [
        t
        for t in tokens
        if not t.startswith("-")
        and not _RANGE_RE.match(t.strip("'\""))
        and ("/" in t or "." in t.rsplit("/", 1)[-1])
    ]


_SHELL_THREE_CHAR_OPS = frozenset({"<<<"})
_SHELL_TWO_CHAR_OPS = frozenset({"||", "&&", ">>", "<<", ">&", "<&"})
_SHELL_ONE_CHAR_OPS = frozenset({"|", "&", ";", ">", "<"})
_SHELL_SEP_TOKENS = frozenset({"|", "||", "&&", ";", "&"})

_READ_SHORT_VALUE_OPTS: dict[str, frozenset[str]] = {
    "head": frozenset({"n", "c"}),
    "tail": frozenset({"n", "c"}),
    "sed": frozenset({"e", "f"}),
    "bat": frozenset({"r", "l", "L", "H", "m"}),
    "nl": frozenset({"b", "d", "f", "h", "i", "l", "n", "s", "v", "w"}),
}
_READ_LONG_VALUE_OPTS: dict[str, frozenset[str]] = {
    "head": frozenset({"--lines", "--bytes"}),
    "tail": frozenset({"--lines", "--bytes"}),
    "sed": frozenset({"--expression", "--file"}),
    "bat": frozenset(
        {
            "--line-range",
            "--lines",
            "--language",
            "--theme",
            "--highlight-line",
            "--map-syntax",
            "--style",
            "--pager",
            "--tabs",
            "--wrap",
            "--color",
            "--decorations",
        }
    ),
    "nl": frozenset(
        {
            "--body-numbering",
            "--section-delimiter",
            "--footer-numbering",
            "--header-numbering",
            "--line-increment",
            "--join-blank-lines",
            "--number-format",
            "--number-separator",
            "--starting-line-number",
            "--number-width",
        }
    ),
}


def _is_output_redirect_op(tok: str) -> bool:
    return bool(re.fullmatch(r"\d*(?:>>?)", tok))


def _is_stdin_file_op(tok: str) -> bool:
    return bool(re.fullmatch(r"0?<", tok))


def _is_stdin_redirect_op(tok: str) -> bool:
    return bool(re.fullmatch(r"0?(?:<<<|<<?|<&)", tok))


def _is_any_redirect_op(tok: str) -> bool:
    return bool(re.fullmatch(r"\d*(?:<<<|>>?|<<?|>&|<&)", tok))


def _read_file_operands(prog: str, args: list[str]) -> list[str]:
    """Extract positional file operands for a recognized read command.

    Handles grouped short options (``-qn 5``, ``-vn 5``), attached values
    (``-n5``, ``--lines=5``), ``--`` end-of-options, and ``sed`` implicit vs.
    explicit (``-e``/``-f``) scripts including GNU reordered options
    (``sed README.md -n -e '1p'``). Explicit ``-`` stdin operands are omitted
    so callers may fall back to redirected stdin when present.
    """
    short_vals = _READ_SHORT_VALUE_OPTS.get(prog, frozenset())
    long_vals = _READ_LONG_VALUE_OPTS.get(prog, frozenset())
    saw_explicit_sed_script = False
    positionals: list[str] = []
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--":
            positionals.extend(args[i + 1 :])
            break
        if tok.startswith("--"):
            opt_name = tok.split("=", 1)[0]
            if prog == "sed" and opt_name in ("--expression", "--file"):
                saw_explicit_sed_script = True
            if "=" in tok:
                i += 1
            elif opt_name in long_vals:
                i += 2
            else:
                i += 1
            continue
        if len(tok) > 1 and tok.startswith("-"):
            flags = tok[1:]
            consumed_next = False
            for idx, ch in enumerate(flags):
                if ch in short_vals:
                    if prog == "sed" and ch in ("e", "f"):
                        saw_explicit_sed_script = True
                    if idx == len(flags) - 1:
                        consumed_next = True
                    break
            i += 2 if consumed_next else 1
            continue
        positionals.append(tok)
        i += 1
    if prog == "sed" and not saw_explicit_sed_script and positionals:
        positionals = positionals[1:]
    return [p for p in positionals if p != "-"]


def _resolve_read_path(
    prog: str,
    args: list[str],
    effective_stdin: str | None,
    workdir: str,
) -> str | None:
    """Resolve the input file path for a recognized read command without fabricating paths."""
    operands = _read_file_operands(prog, args)
    if operands:
        candidates = _path_candidates(operands)
        if candidates:
            return _resolve_path(candidates[-1 if prog == "sed" else 0], workdir)
        return None
    if effective_stdin:
        return _resolve_path(effective_stdin, workdir)
    return None


def _scan_shell_tokens(cmd: str) -> list[tuple[str, bool]]:
    """Lex a POSIX shell command into ``(token, is_operator)`` pairs.

    Preserves the distinction between unquoted shell operators (``is_operator=True``)
    and quoted or backslash-escaped literals (``is_operator=False``), attaches
    unquoted file-descriptor prefixes (e.g. ``2>``, ``2>&``, ``1>>``) to their
    redirection operator, and honors POSIX comment rules: ``#`` begins a comment
    only when unquoted, unescaped, and at the start of a shell word.
    """
    tokens: list[tuple[str, bool]] = []
    buf: list[str] = []
    in_word = False
    word_quoted_or_escaped = False
    i = 0
    n = len(cmd)

    def flush() -> None:
        nonlocal in_word, word_quoted_or_escaped
        if in_word:
            tokens.append(("".join(buf), False))
            buf.clear()
            in_word = False
            word_quoted_or_escaped = False

    while i < n:
        ch = cmd[i]
        if ch in (" ", "\t", "\r", "\n"):
            flush()
            i += 1
            continue
        if not in_word and ch == "#":
            # POSIX: unquoted, unescaped `#` at word start comments to end of line.
            nl = cmd.find("\n", i)
            if nl == -1:
                break
            i = nl + 1
            continue
        if ch == "'":
            in_word = True
            word_quoted_or_escaped = True
            i += 1
            while i < n and cmd[i] != "'":
                buf.append(cmd[i])
                i += 1
            if i < n:
                i += 1
            continue
        if ch == '"':
            in_word = True
            word_quoted_or_escaped = True
            i += 1
            while i < n and cmd[i] != '"':
                if cmd[i] == "\\" and i + 1 < n and cmd[i + 1] in ('"', "\\", "$", "`", "\n"):
                    i += 1
                    if cmd[i] != "\n":
                        buf.append(cmd[i])
                else:
                    buf.append(cmd[i])
                i += 1
            if i < n:
                i += 1
            continue
        if ch == "\\" and i + 1 < n:
            if cmd[i + 1] == "\n":
                i += 2
                continue
            in_word = True
            word_quoted_or_escaped = True
            buf.append(cmd[i + 1])
            i += 2
            continue
        three = cmd[i : i + 3]
        if three in _SHELL_THREE_CHAR_OPS:
            if in_word and not word_quoted_or_escaped and "".join(buf).isdigit():
                fd = "".join(buf)
                buf.clear()
                in_word = False
                word_quoted_or_escaped = False
                tokens.append((fd + three, True))
            else:
                flush()
                tokens.append((three, True))
            i += 3
            continue
        two = cmd[i : i + 2]
        if two in ("<(", ">("):
            # Process substitution `<(...)` / `>(...)` is shell-generated input, not a file path.
            flush()
            depth = 1
            i += 2
            while i < n and depth > 0:
                if cmd[i] == "(":
                    depth += 1
                elif cmd[i] == ")":
                    depth -= 1
                i += 1
            continue
        if two in _SHELL_TWO_CHAR_OPS:
            if two[0] in (">", "<") and in_word and not word_quoted_or_escaped and "".join(buf).isdigit():
                fd = "".join(buf)
                buf.clear()
                in_word = False
                word_quoted_or_escaped = False
                tokens.append((fd + two, True))
            else:
                flush()
                tokens.append((two, True))
            i += 2
            continue
        if ch in _SHELL_ONE_CHAR_OPS:
            if ch in (">", "<") and in_word and not word_quoted_or_escaped and "".join(buf).isdigit():
                fd = "".join(buf)
                buf.clear()
                in_word = False
                word_quoted_or_escaped = False
                tokens.append((fd + ch, True))
            else:
                flush()
                tokens.append((ch, True))
            i += 1
            continue
        in_word = True
        buf.append(ch)
        i += 1

    flush()
    return tokens


def _split_shell_segments(tokens: list[tuple[str, bool]]) -> list[tuple[list[str], str | None]]:
    """Split ``(token, is_operator)`` pairs into ``(words, effective_stdin)`` segments.

    Redirections are evaluated left-to-right within each segment: a later fd-0
    file redirect (``<`` / ``0<``) overrides an earlier one, a later non-file
    stdin redirect (``</dev/null``, ``<<<``, ``<<``, ``0<&``) clears it, and
    non-stdin descriptors (``3<``, ``2>``, etc.) leave ``effective_stdin`` unchanged.
    """
    segments: list[tuple[list[str], str | None]] = []
    current: list[str] = []
    effective_stdin: str | None = None
    saw_redirect = False
    idx = 0
    while idx < len(tokens):
        tok, is_op = tokens[idx]
        if is_op and tok in _SHELL_SEP_TOKENS:
            if current or saw_redirect:
                segments.append((current, effective_stdin))
                current = []
                effective_stdin = None
                saw_redirect = False
            idx += 1
            continue
        if is_op and _is_any_redirect_op(tok):
            saw_redirect = True
            has_target = idx + 1 < len(tokens) and not tokens[idx + 1][1]
            target = tokens[idx + 1][0] if has_target else None
            if _is_stdin_redirect_op(tok):
                if _is_stdin_file_op(tok) and target and target != "/dev/null":
                    effective_stdin = target
                else:
                    effective_stdin = None
            idx += 2 if has_target else 1
            continue
        if not is_op:
            current.append(tok)
        idx += 1
    if current or saw_redirect:
        segments.append((current, effective_stdin))
    return segments


def _unquoted_redirect_target(tokens: list[tuple[str, bool]]) -> str | None:
    """Return the first unquoted shell output-redirection target (`>`, `>>`, `1>`, etc.)."""
    for idx, (tok, is_op) in enumerate(tokens):
        if is_op and _is_output_redirect_op(tok) and idx + 1 < len(tokens):
            target, target_is_op = tokens[idx + 1]
            if not target_is_op and target and not target.startswith("&") and target != "/dev/null":
                return target
    return None


def _extract_edit_path(
    cmd: str,
    tokens: list[str],
    workdir: str = "",
    *,
    shell_tokens: list[tuple[str, bool]] | None = None,
) -> str | None:
    patch_match = _PATCH_FILE_RE.search(cmd)
    if patch_match:
        return _resolve_path(patch_match.group(1), workdir)

    lexed = shell_tokens if shell_tokens is not None else _scan_shell_tokens(cmd)
    redirect_target = _unquoted_redirect_target(lexed)
    if redirect_target:
        return _resolve_path(redirect_target, workdir)

    segments = _split_shell_segments(lexed)
    for seg_words, _ in segments:
        if not seg_words:
            continue
        prog = seg_words[0].rsplit("/", 1)[-1]
        if prog == "tee":
            paths = _path_candidates(seg_words[1:])
            if paths:
                return _resolve_path(paths[0], workdir)

    first = segments[0][0] if segments and segments[0][0] else tokens
    if first:
        prog = first[0].rsplit("/", 1)[-1]
        if prog == "sed" and any(t == "-i" or t.startswith("-i") for t in first[1:]):
            paths = _path_candidates(first[1:])
            if paths:
                return _resolve_path(paths[-1], workdir)
    return None


_POSIX_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "fish", "ash", "ksh"})
_POSIX_LONG_VALUE_OPTS = frozenset({"--rcfile", "--init-file"})
_POWERSHELLS = frozenset({"pwsh", "pwsh.exe", "powershell", "powershell.exe"})


def _unwrap_codex_command(cmd: object) -> tuple[str, list[str] | None]:
    """Return ``(command_text, direct_argv)`` for a Codex command string or list.

    When ``cmd`` is a shell-wrapper argv (e.g. ``["bash", "--noprofile", "-c", "..."]``,
    ``["bash", "-c", "--", "..."]``, or ``["bash", "-co", "pipefail", "..."]``),
    returns ``(script_text, None)`` so shell redirection and pipelines are parsed.
    When ``cmd`` is a direct argument vector (e.g. ``["sed", "-n", "/a > b/p", "f.py"]``),
    returns ``(shlex.join(parts), parts)`` so literal arguments are not misread as
    shell redirection or pipes.
    """
    if isinstance(cmd, str):
        return cmd, None
    if not isinstance(cmd, list) or not cmd:
        return "", None
    parts = [str(part) for part in cmd]
    exe = os.path.basename(parts[0].replace("\\", "/")).lower()
    if len(parts) >= 3:
        if exe in _POSIX_SHELLS:
            saw_c = False
            i = 1
            while i < len(parts):
                arg = parts[i]
                if arg == "--":
                    i += 1
                    break
                if arg in _POSIX_LONG_VALUE_OPTS:
                    i += 2
                    continue
                if arg.startswith("--"):
                    i += 1
                    continue
                if len(arg) >= 2 and arg[0] in ("-", "+") and arg[1:].isalpha():
                    flags = arg[1:]
                    if arg[0] == "-" and "c" in flags:
                        saw_c = True
                    # `-o` / `+o` consumes the next argument as the option name,
                    # even when grouped with `-c` (e.g. `-co pipefail`).
                    if "o" in flags:
                        i += 2
                    else:
                        i += 1
                    continue
                break
            if saw_c and i < len(parts):
                return parts[i], None
        elif exe in ("cmd", "cmd.exe"):
            i = 1
            while i < len(parts) - 1:
                flag = parts[i].lower()
                if flag in ("/c", "/k"):
                    return parts[i + 1], None
                if flag.startswith("/"):
                    i += 1
                    continue
                break
        elif exe in _POWERSHELLS:
            i = 1
            while i < len(parts) - 1:
                flag = parts[i].lower()
                if flag in ("-c", "-command"):
                    return parts[i + 1], None
                if flag.startswith("-"):
                    i += 1
                    continue
                break
    return shlex.join(parts), parts


def extract_codex_command(cmd: object) -> str:
    """Normalize a Codex shell command string or argv list into a command string.

    Unwraps recognized shell-wrapper invocations (including startup flags before
    ``-c``/``/c``/``-Command``) while preserving direct argument vectors.
    """
    text, _ = _unwrap_codex_command(cmd)
    return text


def classify_codex_call(payload: dict) -> tuple[str, str | None, bool]:
    """Extract the command from either Codex shell tool."""
    try:
        args = json.loads(payload.get("arguments", "{}"))
    except (json.JSONDecodeError, TypeError):
        args = {}
    if not isinstance(args, dict):
        args = {}
    raw_cmd = args.get("cmd" if payload["name"] == "exec_command" else "command")
    cmd, direct_argv = _unwrap_codex_command(raw_cmd)
    return classify_command(cmd, args.get("workdir", ""), direct_argv=direct_argv)


def classify_command(
    cmd: str, workdir: str = "", *, direct_argv: list[str] | None = None
) -> tuple[str, str | None, bool]:
    """Classify a shell command: (category, file_path|None, is_partial).

    Categories: read, search, git, edit, build/test, compound, other.
    For reads and edits, the path is resolved against ``workdir`` when relative.
    When ``direct_argv`` is provided, arguments were passed directly without a
    shell interpreter, so literal ``>``/``>>``/``|``/``&&`` tokens are not treated
    as shell redirection or pipelines.
    """
    c = cmd.strip()
    shell_tokens: list[tuple[str, bool]] | None = None
    segments: list[tuple[list[str], str | None]] = []
    effective_stdin: str | None = None
    if direct_argv is not None:
        toks = [t for t in direct_argv if t]
    else:
        shell_tokens = _scan_shell_tokens(c)
        segments = _split_shell_segments(shell_tokens)
        toks, effective_stdin = segments[0] if segments else ([], None)
    if not toks:
        if direct_argv is None and shell_tokens is not None:
            edit_path = _extract_edit_path(c, [], workdir, shell_tokens=shell_tokens)
            if edit_path:
                return "edit", edit_path, False
            if len(segments) > 1:
                for seg_words, seg_stdin in segments[1:]:
                    if not seg_words:
                        continue
                    cat, fpath, partial = classify_command("", workdir, direct_argv=seg_words)
                    if cat == "read":
                        if fpath is None and seg_stdin:
                            fpath = _resolve_read_path(
                                seg_words[0].rsplit("/", 1)[-1],
                                seg_words[1:],
                                seg_stdin,
                                workdir,
                            )
                        return cat, fpath, partial
                return "compound", None, False
        return "other", None, False

    if direct_argv is None:
        edit_path = _extract_edit_path(c, toks, workdir, shell_tokens=shell_tokens)
        if edit_path or any(
            seg_words and seg_words[0].rsplit("/", 1)[-1] == "apply_patch"
            for seg_words, _ in segments
        ):
            return "edit", edit_path, False
    else:
        prog0 = toks[0].rsplit("/", 1)[-1]
        if prog0 == "apply_patch":
            return "edit", _extract_edit_path(c, toks, workdir), False
        if prog0 == "tee":
            paths = _path_candidates(toks[1:])
            return "edit", _resolve_path(paths[0], workdir) if paths else None, False
        if prog0 == "sed" and any(t == "-i" or t.startswith("-i") for t in toks[1:]):
            paths = _path_candidates(toks[1:])
            return "edit", _resolve_path(paths[-1], workdir) if paths else None, False

    prog = toks[0].rsplit("/", 1)[-1]

    if prog in _READ_PROGS:
        fpath = _resolve_read_path(prog, toks[1:], effective_stdin, workdir)
        partial = (
            prog in ("sed", "head", "tail")
            or any(_RANGE_RE.match(t.strip("'\"")) for t in toks[1:])
            or "--lines" in toks[1:]
        )
        return "read", fpath, partial
    if prog in _SEARCH_PROGS:
        return "search", None, False
    if prog == "git":
        return "git", None, False
    if prog in _BUILD_PROGS:
        return "build/test", None, False
    if direct_argv is None and len(segments) > 1:
        for seg_words, seg_stdin in segments[1:]:
            if not seg_words:
                continue
            cat, fpath, partial = classify_command("", workdir, direct_argv=seg_words)
            if cat == "read":
                if fpath is None and seg_stdin:
                    fpath = _resolve_read_path(
                        seg_words[0].rsplit("/", 1)[-1],
                        seg_words[1:],
                        seg_stdin,
                        workdir,
                    )
                return cat, fpath, partial
        return "compound", None, False
    return "other", None, False


def _output_text(payload: dict) -> str:
    out = payload.get("output", "")
    if isinstance(out, dict):
        out = out.get("output", "") or str(out)
    return str(out)


def audit_codex(root: Path) -> CodexAuditReport:
    """Audit all Codex ``*.jsonl`` transcripts under ``root``."""
    r = CodexAuditReport()
    calls: Counter[str] = Counter()
    cat_bytes: Counter[str] = Counter()
    read_sizes: list[int] = []
    per_file_reads: Counter[str] = Counter()

    for path in sorted(root.glob("**/*.jsonl")):
        pending: dict[str, str] = {}
        seen_paths: set[str] = set()
        saw_lines = False
        try:
            with path.open(errors="replace") as f:
                for raw in f:
                    try:
                        line = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    saw_lines = True
                    pl = line.get("payload") or {}
                    t = pl.get("type")
                    if t == "function_call" and pl.get("name") in ("exec_command", "shell_command"):
                        cat, fpath, partial = classify_codex_call(pl)
                        r.exec_calls += 1
                        calls[cat] += 1
                        pending[pl.get("call_id", "")] = cat
                        if cat == "read":
                            r.read_calls += 1
                            r.reads_partial += partial
                            if fpath:
                                if fpath in seen_paths:
                                    r.rereads_same_path += 1
                                seen_paths.add(fpath)
                                per_file_reads[fpath] += 1
                    elif t == "function_call_output":
                        size = len(_output_text(pl).encode("utf-8", errors="replace"))
                        r.total_output_bytes += size
                        cat = pending.get(pl.get("call_id", ""), "untracked")
                        cat_bytes[cat] += size
                        if cat == "read":
                            r.read_bytes += size
                            read_sizes.append(size)
                            if size >= MATURE_FLOOR:
                                r.reads_over_floor += 1
        except OSError:
            continue
        if saw_lines:
            r.sessions += 1

    r.calls_by_category = dict(calls.most_common())
    r.bytes_by_category = dict(cat_bytes.most_common())
    r.distinct_files_read = len(per_file_reads)
    if read_sizes:
        rs = sorted(read_sizes)
        r.read_size_p50 = rs[len(rs) // 2]
        r.read_size_p90 = rs[int(len(rs) * 0.9)]
    r.top_reread_files = [
        (f.rsplit("/", 1)[-1], n) for f, n in per_file_reads.most_common(5) if n > 1
    ]
    return r


def render_codex_text(r: CodexAuditReport) -> str:
    """Human-readable Codex audit summary."""
    total = r.total_output_bytes or 1
    out: list[str] = []
    out.append("── codex read-pattern audit ──")
    out.append(f"  sessions: {r.sessions}, shell calls: {r.exec_calls}")
    out.append(f"  output bytes by category ({total / 1e6:.1f}MB total):")
    for cat, b in r.bytes_by_category.items():
        out.append(f"    {cat:<12} {b / 1e6:>6.2f}MB  {100 * b / total:.1f}%")
    rc = r.read_calls or 1
    out.append(
        f"  reads: {r.read_calls} ({100 * r.reads_partial / rc:.0f}% partial slices); "
        f"re-reads of same path: {r.rereads_same_path} ({100 * r.rereads_same_path / rc:.0f}%)"
    )
    out.append(
        f"  distinct files read: {r.distinct_files_read}; read size p50={r.read_size_p50}B "
        f"p90={r.read_size_p90}B; ≥{MATURE_FLOOR}B: {r.reads_over_floor} "
        f"({100 * r.reads_over_floor / rc:.0f}%)"
    )
    if r.top_reread_files:
        out.append(f"  most re-read files: {r.top_reread_files}")
    return "\n".join(out)
