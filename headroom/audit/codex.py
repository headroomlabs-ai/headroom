"""Codex transcript audit — read-pattern analysis for shell-based clients.

Codex has no structured Read tool: it reads files through shell commands
(``cat``, ``sed -n 'a,bp'``, ``head``/``tail``, ``nl``). This module
classifies ``exec_command`` calls in Codex session transcripts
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
import ntpath
import re
import shlex
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from headroom.shell_words import (
    GET_CONTENT_NAMES,
    get_content_paths,
    is_windows_dir,
    program_name,
    split_powershell,
    split_statements,
)

# Programs whose output is file content.
_READ_PROGS = frozenset({"cat", "sed", "head", "tail", "nl", "bat", "more"})
_SEARCH_PROGS = frozenset({"rg", "grep", "ugrep", "ag", "fd", "find"})
# What the same jobs are called in PowerShell, which Codex uses on Windows
# (names compared lowercased; `cat`, `type` and `gc` are Get-Content there).
_POWERSHELL_READ_PROGS = _READ_PROGS | GET_CONTENT_NAMES
_POWERSHELL_SEARCH_PROGS = _SEARCH_PROGS | {"select-string", "sls"}
# Get-Content parameters that read only part of a file.
_POWERSHELL_PARTIAL_FLAGS = frozenset({"-totalcount", "-head", "-first", "-tail", "-last"})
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
    if is_windows_dir(workdir):
        # One key per file however it was spelled: `src/a.py`, `src\a.py`, `C:\r\src\a.py`.
        return ntpath.normpath(ntpath.join(workdir, p))
    if workdir and not p.startswith("/"):
        return f"{workdir.rstrip('/')}/{p}"
    return p


def _path_candidates(tokens: list[str]) -> list[str]:
    return [
        t
        for t in tokens
        if not t.startswith("-")
        and not _RANGE_RE.match(t.strip("'\""))
        and ("/" in t or "\\" in t or "." in re.split(r"[\\/]", t)[-1])
    ]


def _words(text: str, windows: bool) -> list[str]:
    """Split a command into words: PowerShell rules on Windows, POSIX elsewhere."""
    try:
        return split_powershell(text) if windows else shlex.split(text)
    except ValueError:
        return text.split()


def _get_content_paths(cmd: str) -> list[str]:
    """The files the Get-Content call that starts ``cmd`` reads, by its own parameters."""
    first = re.split(r"&&|\|", cmd, maxsplit=1)[0]
    try:
        words = split_powershell(first, mark_arrays=True)
    except ValueError:
        return []
    return get_content_paths(words[1:])


def _extract_edit_path(cmd: str, tokens: list[str], workdir: str = "") -> str | None:
    patch_match = _PATCH_FILE_RE.search(cmd)
    if patch_match:
        return _resolve_path(patch_match.group(1), workdir)

    redirect_match = _REDIRECT_RE.search(cmd)
    if redirect_match:
        return _resolve_path(redirect_match.group(1), workdir)

    windows = is_windows_dir(workdir)
    parts = re.split(r"&&|\|", cmd)
    for part in parts:
        ptoks = _words(part.strip(), windows)
        if not ptoks:
            continue
        prog = program_name(ptoks[0], windows)
        if prog == "tee":
            paths = _path_candidates(ptoks[1:])
            if paths:
                return _resolve_path(paths[0], workdir)

    if tokens:
        prog = program_name(tokens[0], windows)
        if prog == "sed" and any(t == "-i" or t.startswith("-i") for t in tokens[1:]):
            paths = _path_candidates(tokens[1:])
            if paths:
                return _resolve_path(paths[-1], workdir)
    return None


def classify_command(cmd: str, workdir: str = "") -> tuple[str, str | None, bool]:
    """Classify a shell command: (category, file_path|None, is_partial).

    Categories: read, search, git, edit, build/test, compound, other.
    For reads and edits, the path is resolved against ``workdir`` when relative.
    A Windows ``workdir`` means Codex ran the command in PowerShell, so it is
    split by PowerShell's rules (``\\`` is a path separator, not an escape) and
    PowerShell's own read and search commands are recognized.
    """
    c = cmd.strip()
    windows = is_windows_dir(workdir)
    toks = _words(c, windows)
    if not toks:
        return "other", None, False

    edit_path = _extract_edit_path(c, toks, workdir)
    if edit_path or "apply_patch" in c:
        return "edit", edit_path, False

    if windows:
        # `gc a.py; gc b.py` is two statements: the first decides, like a pipeline's.
        statements = split_statements(c)
        if not statements:  # only separators, e.g. a recorded `;`
            return "other", None, False
        c = statements[0]
        toks = _words(c, windows)
    prog = program_name(toks[0], windows)

    if prog in (_POWERSHELL_READ_PROGS if windows else _READ_PROGS):
        if windows and prog in GET_CONTENT_NAMES:
            candidates = _get_content_paths(c)
        else:
            candidates = _path_candidates(toks[1:])
        fpath = _resolve_path(candidates[0], workdir) if candidates else None
        partial = (
            prog in ("sed", "head", "tail")
            or any(_RANGE_RE.match(t.strip("'\"")) for t in toks[1:])
            or "--lines" in c
            or (
                windows
                and any(t.lower().split(":", 1)[0] in _POWERSHELL_PARTIAL_FLAGS for t in toks[1:])
            )
        )
        return "read", fpath, partial
    if prog in (_POWERSHELL_SEARCH_PROGS if windows else _SEARCH_PROGS):
        return "search", None, False
    if prog == "git":
        return "git", None, False
    if prog in _BUILD_PROGS:
        return "build/test", None, False
    if "&&" in cmd or "|" in cmd:
        for part in re.split(r"&&|\|", cmd):
            cat, fpath, partial = classify_command(part, workdir)
            if cat == "read":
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
                    if t == "function_call" and pl.get("name") == "exec_command":
                        try:
                            args = json.loads(pl.get("arguments", "{}"))
                        except (json.JSONDecodeError, TypeError):
                            args = {}
                        cat, fpath, partial = classify_command(
                            args.get("cmd", ""), args.get("workdir", "")
                        )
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
        (ntpath.basename(f) if is_windows_dir(f) else f.rsplit("/", 1)[-1], n)
        for f, n in per_file_reads.most_common(5)
        if n > 1
    ]
    return r


def render_codex_text(r: CodexAuditReport) -> str:
    """Human-readable Codex audit summary."""
    total = r.total_output_bytes or 1
    out: list[str] = []
    out.append("── codex read-pattern audit ──")
    out.append(f"  sessions: {r.sessions}, exec_command calls: {r.exec_calls}")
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
