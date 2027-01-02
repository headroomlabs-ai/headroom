"""Format-native, reversible lossless compaction for no-CCR proxy mode.

Every helper keeps its output *looking like its own type* — grep stays grep,
logs stay logs, diffs stay diffs. The run collapse and the grep directory
heading fold (with their inverses) run in Rust
(``crates/headroom-core/src/transforms/pipeline/reformats``), byte-identical
to the Python bodies they replaced for ASCII digits and whitespace. The grep
file heading (with its ``clocks`` mode), the path-listing fold (with its
``backslash`` mode), the block fold, the diff index strip and ``strip_ansi``
are still Python. No retrieval
marker (``<<ccr:…>>`` / ``Retrieve …``) is ever emitted, so the proxy needs
no MCP retrieve round-trip to stay recoverable.

The reversible transforms ship with exact inverses and are self-checked at
runtime by :func:`compact_lossless`: if a round-trip does not reproduce the
original (modulo intentionally-dropped non-semantic bits such as ANSI color)
or the result is not actually smaller, the original content is returned
unchanged. Nothing here raises.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from collections.abc import Callable
from functools import partial
from typing import cast

__all__ = [
    "strip_ansi",
    "collapse_runs",
    "expand_runs",
    "is_run_collapsed",
    "fold_repeated_blocks",
    "unfold_repeated_blocks",
    "search_heading",
    "search_unheading",
    "search_dir_heading",
    "search_dir_unheading",
    "diff_strip_index",
    "compact_lossless",
    "rust_lossless_pass",
    "terminal_cleanup",
    "command_allows_cleanup",
    "has_clock",
]

from ..exceptions import CompressionError
from ..log_safety import describe_exception, safe_id

logger = logging.getLogger(__name__)

# ANSI CSI SGR (color/style) escape sequences: ESC [ ... m. Stripping them is
# one-way, so no fold in this module does it (see ``terminal_cleanup``).
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

# syslog-style run-collapse marker. The count is captured for exact inversion.
_RUN_MARKER_RE = re.compile(r"^\.\.\. \(repeated (\d+) times\)$")

# multi-line block back-reference marker. Length and distance (both in lines,
# in ORIGINAL coordinates) are captured for exact inversion: everything before
# a marker expands to the exact original prefix, so `distance` lines back in
# the expanded output is the block's first occurrence.
_BLOCK_MARKER_RE = re.compile(r"^\.\.\. \(repeats (\d+) lines from (\d+) lines back\)$")

# fold_repeated_blocks search bounds: minimum/maximum block length worth a
# marker, candidate anchors per line, and an input size cap so the scan stays
# negligible on huge payloads.
_FOLD_MIN_BLOCK = 3
_FOLD_MAX_BLOCK = 64
_FOLD_MAX_CANDIDATES = 8
_FOLD_MAX_LINES = 20_000

# grep/ripgrep default row shape: ``path:line:content``. ``line`` is digits;
# ``path`` must not itself look like ``line:content`` (i.e. not start with a
# bare number) so we don't mis-split a heading-form ``line:content`` row.
_GREP_ROW_RE = re.compile(r"^(?P<path>[^\n:]+):(?P<line>\d+):(?P<content>.*)$")
# heading-form data row (``line:content``) produced by search_heading.
_HEADING_ROW_RE = re.compile(r"^(?P<line>\d+):(?P<content>.*)$")

# A timestamped log line is NOT a grep row, but it has the same colon-delimited
# shape: ``2026-09-02 14:30:00 [FATAL] ...`` splits as path=``2026-09-02 14``,
# line=``30``, content=``00 [FATAL] ...``. Folding it hoists the date+hour into
# a heading and strips it from every row, so the model sees ``30:00 [FATAL]``
# and has to reconstruct the clock itself. The fold round-trips exactly, so the
# inverse-check in compact_lossless cannot catch it -- it must be excluded here.
_TIMESTAMP_ROW_RE = re.compile(
    r"^\s*\[?(?:"
    r"\d{4}-\d{2}-\d{2}[ T]\d{1,2}:\d{2}"  # 2026-09-02 14:30 / ISO 8601 'T'
    r"|\d{4}/\d{2}/\d{2}[ T]\d{1,2}:\d{2}"  # Go log, nginx error log: 2026/09/02 14:30
    r"|\d{2}/\d{2}/\d{2,4}[ T]\d{1,2}:\d{2}"  # 09/02/2026 14:30
    r"|[A-Z][a-z]{2}\s+\d{1,2}\s+\d{1,2}:\d{2}"  # syslog: Aug 16 11:02
    r"|[A-Z][a-z]{2} [A-Z][a-z]{2}\s+\d{1,2} \d{2}:\d{2}"  # ctime, Apache error log: Wed Sep 02 14:30
    r"|\d{2}-[A-Z][a-z]{2}-\d{4} \d{2}:\d{2}"  # Tomcat OneLineFormatter: 02-Sep-2026 14:30
    r"|[IWEF]\d{4}\s+\d{1,2}:\d{2}"  # klog/glog: E0902 14:30
    r"|[DIWEFA], \[\d{4}-\d{2}-\d{2}T\d{2}:\d{2}"  # Ruby Logger: I, [2026-09-02T14:30
    # Common/combined access log: 10.0.0.7 - - [02/Sep/2026:14:30:00. The
    # fields hold no ':', so a `grep -n` row (`path:12:10.0.0.7 - - [...`) is
    # not claimed. The host takes name/IPv4 characters only, capped at 255
    # (DNS names are at most 253), so a grep row's path or a long unbroken
    # line is not scanned to its end.
    r"|[\w.-]{1,255} [^\s:]+ [^\s:]+ \[\d{2}/[A-Z][a-z]{2}/\d{4}:\d{2}:\d{2}"
    r"|\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?(?:\s|\]|$)"  # bare 15:03:53 / [15:03:53]
    r")"
)

# A clock behind a prefix has the grep-row shape as well: ``git blame``
# (``c75ebdee6 (Dev One  2026-07-02 19:04:14 -0700  3) ...``), Java's default log
# (``Nov 24, 2026 10:46:15 AM ...``), ``worker[14:10:10] ...``, ``ts=14:10:10 ...``.
# Cut at its first colon, the heading ends in the hour and the rows start at the
# minute. ``clocks=True`` cuts before the hour where it follows an ISO date, a year
# or an opener (``[``, ``=``, a quote, or Docker Compose's ``| ``; ``\x22`` is the
# quote). Without one it may be a file and a line (``report14:30:10``), so it is
# cut as on main.
_CLOCK_HEADING_RE = re.compile(r"(?:\d{4}-\d{2}-\d{2}[ T]|, \d{4} |\| |[\[=\x22])$")
_CLOCK_ROW_RE = re.compile(r"\d{1,2}:[0-5]\d:[0-5]\d(?!\d)")


def has_clock(text: str) -> bool:
    """True when ``text`` holds an ``H:MM:SS`` clock (see ``_CLOCK_ROW_RE``)."""
    return _CLOCK_ROW_RE.search(text) is not None


def _opens_a_clock(text: str) -> bool:
    """True when ``text`` ends in an opener (see ``_CLOCK_HEADING_RE``)."""
    return text[-1:] in ' T=["' and _CLOCK_HEADING_RE.search(text) is not None


def _keeps_its_colon(row: str) -> bool:
    """``:10:30:10 x``: a grep row that kept its ":" under a clock heading."""
    return row[:1] == ":" and _CLOCK_ROW_RE.match(row, 1) is not None


def _heading_splits(lines: list[str], clocks: bool) -> list[tuple[str, str] | None]:
    """``(heading, row)`` for each line :func:`search_heading` can fold, else ``None``."""
    splits: list[tuple[str, str] | None] = []
    for line in lines:
        m = None if _TIMESTAMP_ROW_RE.match(line) else _GREP_ROW_RE.match(line)
        if m is None:
            splits.append(None)
            continue
        cut = m.start("line")
        if clocks and _CLOCK_ROW_RE.match(line, cut) and _opens_a_clock(m["path"]):
            # Under ``ts=``, the row ``10:30:10 x`` of the grep row ``ts=:10:30:10 x``
            # would read as the clock ``ts=10:30:10 x``, so it keeps its ":" (no grep
            # or ripgrep row starts with one). Without clocks this is main's fold.
            cut -= 1
        splits.append((m["path"], line[cut:]))
    if not clocks:
        return splits
    # Lines whose first colon is inside a clock that follows an opener: the path ends
    # in its hour. A clock with no opener (``report14:30:10``) is cut as on main.
    hours: dict[int, tuple[str, int]] = {}
    for i, split in enumerate(splits):
        if split and split[0][-1] in "0123456789":  # most paths end in a letter
            hour = len(split[0].rstrip("0123456789"))
            if _CLOCK_ROW_RE.match(lines[i], hour) and _opens_a_clock(lines[i][:hour]):
                hours[i] = split[0], hour
    # A path that also has a row that is no clock is a file (``notes=14``) and folds
    # by path; any other such clock is cut before its hour.
    files = {split[0] for i, split in enumerate(splits) if split and i not in hours}
    for i, (path, hour) in hours.items():
        if path not in files:
            splits[i] = lines[i][:hour], lines[i][hour:]
    return splits


# unified-diff ``index <sha>..<sha> <mode>`` line. A text diff still applies
# without it (git only uses it for rename/blob bookkeeping); a binary one does
# not, as git apply reads the binary file's blob IDs from it.
_DIFF_INDEX_RE = re.compile(r"^index [0-9a-fA-F]+\.\.[0-9a-fA-F]+( [0-7]+)?$")
# The lines git may print between ``diff --git`` and the ``index`` line.
_GIT_EXTENDED_HEADERS = (
    "old mode ",
    "new mode ",
    "deleted file mode ",
    "new file mode ",
    "copy from ",
    "copy to ",
    "rename from ",
    "rename to ",
    "similarity index ",
    "dissimilarity index ",
)
# The start of a text hunk, read from the lines after an ``index`` line.
_DIFF_HUNK_START_RE = re.compile(r"(?:--- [^\n]*\n\+\+\+ [^\n]*\n)?@@ ")
# What follows a file header with no body: the next file's header or the ``-- ``
# signature line that ends a format-patch patch (or the end of the text).
_DIFF_NO_BODY_RE = re.compile(r"diff --git |-- (?:\n|$)")
# Git's empty blob, in SHA-1 and in SHA-256 repositories.
_EMPTY_BLOB_IDS = (
    "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391",
    "473a0f4c3be8a93681a267e3b1e9a7dcda1185436fe141f7749120a303721813",
)


def _is_empty_file_index(mode_line: str, index_line: str) -> bool:
    """The index line of an empty file added or deleted.

    The mode line says which side holds the file, and that side's ID (short or
    ``--full-index``) is git's empty blob, so the line names no content.
    """
    old, new = index_line.split(" ")[1].split("..")
    if mode_line.startswith("new file mode "):
        blob = new
    elif mode_line.startswith("deleted file mode "):
        blob = old
    else:
        return False
    return any(full.startswith(blob) for full in _EMPTY_BLOB_IDS)


def strip_ansi(text: str) -> str:
    """Remove ANSI CSI/SGR (color) escape sequences. Color is non-semantic."""
    return _ANSI_RE.sub("", text)


def _split_keep_trailing(text: str) -> tuple[list[str], bool]:
    """Split into lines, remembering whether a trailing newline was present.

    Returns (lines, had_trailing_newline). This lets the run helpers rejoin
    byte-exactly instead of always appending or always dropping a newline.
    """
    if text == "":
        return [], False
    had_trailing = text.endswith("\n")
    body = text[:-1] if had_trailing else text
    return body.split("\n"), had_trailing


def _join(lines: list[str], had_trailing: bool) -> str:
    out = "\n".join(lines)
    if had_trailing:
        out += "\n"
    return out


def collapse_runs(text: str) -> str:
    """Collapse runs of >=2 identical consecutive lines (syslog convention).

    A run of N (N>=2) identical lines becomes the line once followed by
    ``... (repeated N times)``. Exact inverse: :func:`expand_runs`.
    Runs in Rust (``reformats::line_runs``).
    """
    if not _crosses_into_rust(text):
        return text
    from headroom._core import lossless_collapse_runs

    return cast(str, lossless_collapse_runs(text))


class _ExpansionLimitExceeded(CompressionError):
    """An inverse would produce more text than its ``max_chars`` allows."""


class _OutputBudget:
    """Characters an inverse may still emit (``None`` = unlimited).

    A line costs its length plus its newline, so the budget also bounds the
    line count. Checked before each append, so an oversized expansion is
    refused before it is allocated.
    """

    def __init__(self, max_chars: int | None, had_trailing: bool, newline: int = 1) -> None:
        self.max_chars = max_chars
        self.used = 0
        # Without a trailing newline, the join drops the newline charged to
        # the last line, so that many more characters fit.
        self.slack = 0 if had_trailing else newline

    def take(self, chars: int) -> None:
        if self.max_chars is None:
            return
        self.used += chars
        if self.used > self.max_chars + self.slack:
            raise _ExpansionLimitExceeded(
                "Lossless inverse would exceed its size limit",
                details={"max_chars": self.max_chars, "requested": self.used},
            )


def expand_runs(text: str, max_chars: int | None = None) -> str:
    """Exact inverse of :func:`collapse_runs`.

    Repeat counts are read from the text itself, so a marker line already in
    the input can ask for any amount of output. With ``max_chars`` set, an
    expansion that would take the output past it raises before allocating.
    Runs in Rust, whose bound is in bytes: for non-ASCII text the bound is
    widened to ``4 * max_chars`` (a character is at most four UTF-8 bytes),
    which caps the allocation, and the character count is checked after.
    Only ASCII-digit counts that fit a machine word are markers; any other
    ``... (repeated N times)`` line is ordinary text and kept as is.
    Text Rust cannot read (see :func:`_crosses_into_rust`) was never folded
    and is returned as is, within the same ``max_chars`` limit.
    """
    if not _crosses_into_rust(text):
        if max_chars is not None and len(text) > max_chars:
            raise _ExpansionLimitExceeded(
                "Lossless inverse would exceed its size limit",
                details={"max_chars": max_chars, "requested": len(text)},
            )
        return text
    from headroom._core import lossless_expand_runs

    if max_chars is None:
        limit = sys.maxsize
    else:
        limit = max_chars if text.isascii() else 4 * max_chars
    expanded = lossless_expand_runs(text, limit)
    if expanded is None or (max_chars is not None and len(expanded) > max_chars):
        raise _ExpansionLimitExceeded(
            "Lossless inverse would exceed its size limit",
            details={"max_chars": max_chars},
        )
    return cast(str, expanded)


def is_run_collapsed(text: str) -> bool:
    """True if any run-collapse marker line is present."""
    for line in text.split("\n"):
        if _RUN_MARKER_RE.match(line):
            return True
    return False


def fold_repeated_blocks(text: str) -> str:
    """Collapse multi-line blocks that repeat earlier content into back-refs.

    The block-level generalization of :func:`collapse_runs`: a run of K
    consecutive lines (K >= 3) that exactly reproduces K lines seen D lines
    earlier becomes ``... (repeats K lines from D lines back)``. The repeats
    need not be adjacent, which is what config payloads actually look like —
    k8s container stanzas repeat with only the ``name:`` line differing, so
    their identical tails fold even though no two whole stanzas are
    consecutive. Coordinates are in original lines: the fold is only taken
    when the block does not overlap its anchor (K <= D), so on expansion the
    referenced region is always already reconstructed.
    Exact inverse: :func:`unfold_repeated_blocks`.
    """
    lines, had_trailing = _split_keep_trailing(text)
    n = len(lines)
    if n < _FOLD_MIN_BLOCK * 2 or n > _FOLD_MAX_LINES:
        return text
    positions: dict[str, list[int]] = {}
    out: list[str] = []
    i = 0
    while i < n:
        best_len = 0
        best_dist = 0
        for q in reversed(positions.get(lines[i], ())):
            max_len = min(_FOLD_MAX_BLOCK, n - i, i - q)
            length = 0
            while length < max_len and lines[q + length] == lines[i + length]:
                length += 1
            if length > best_len:
                best_len = length
                best_dist = i - q
        if best_len >= _FOLD_MIN_BLOCK:
            marker = f"... (repeats {best_len} lines from {best_dist} lines back)"
            block_chars = sum(len(lines[i + k]) + 1 for k in range(best_len))
            if block_chars > len(marker) + 1:
                out.append(marker)
                for k in range(best_len):
                    _remember(positions, lines[i + k], i + k)
                i += best_len
                continue
        _remember(positions, lines[i], i)
        out.append(lines[i])
        i += 1
    return _join(out, had_trailing)


def _remember(positions: dict[str, list[int]], line: str, index: int) -> None:
    """Track recent original positions of `line`, bounded per distinct line."""
    bucket = positions.setdefault(line, [])
    bucket.append(index)
    if len(bucket) > _FOLD_MAX_CANDIDATES:
        del bucket[0]


def unfold_repeated_blocks(text: str, max_chars: int | None = None) -> str:
    """Exact inverse of :func:`fold_repeated_blocks`.

    ``max_chars`` bounds the output as in :func:`expand_runs`; without it,
    chained markers can double the output once per marker line.
    """
    lines, had_trailing = _split_keep_trailing(text)
    if not lines:
        return text
    budget = _OutputBudget(max_chars, had_trailing)
    out: list[str] = []
    for line in lines:
        m = _BLOCK_MARKER_RE.match(line)
        if m:
            length, dist = int(m.group(1)), int(m.group(2))
            start = len(out) - dist
            if start >= 0 and length <= dist:
                # Cost the block before copying it; same order of work as
                # the copy, no extra allocation.
                budget.take(sum(len(out[k]) + 1 for k in range(start, start + length)))
                out.extend(out[start : start + length])
                continue
        budget.take(len(line) + 1)
        out.append(line)
    return _join(out, had_trailing)


def search_heading(text: str, *, clocks: bool = False) -> str:
    """Convert grep ``path:line:content`` rows into ripgrep --heading form.

    Consecutive rows sharing a path collapse to the path once on its own line
    (a *header* line), then ``line:content`` rows beneath it. Lines that don't
    match the ``path:line:content`` shape are passed through untouched. No
    blank separators are inserted (they would be ambiguous with passthrough
    content), keeping the transform exactly reversible via
    :func:`search_unheading`.

    With ``clocks=True`` a clock behind an opener stays whole on its row (see
    ``_CLOCK_HEADING_RE``), under a heading only if the next line shares it, and a
    grep row that would read as one keeps its ``:`` (``ts=`` over ``:10:30:10 x``).
    Pass the same flag to :func:`search_unheading`.
    """
    lines, had_trailing = _split_keep_trailing(text)
    if not lines:
        return text
    splits = _heading_splits(lines, clocks)
    out: list[str] = []
    current: str | None = None
    for i, line in enumerate(lines):
        split = splits[i]
        if split is None:
            # Any non-grep-row line ends the current file grouping.
            out.append(line)
            current = None
            continue
        heading, row = split
        after = splits[i + 1] if i + 1 < len(lines) else None
        if (
            clocks
            and i + 1 < len(lines)
            and _keeps_its_colon(lines[i + 1])
            and _opens_a_clock(heading)
        ):
            # A plain line like ``:10:30:10 x`` (no grep row starts with ":") right
            # after a clock heading's group would read as one of its rows, so the row
            # before it stays whole.
            out.append(line)
            current = None
            continue
        if heading != current:
            # A clock, or a heading that keeps its ":", drops nothing from the row,
            # so on its own it would only add a line.
            whole = len(heading) + len(row) == len(line)
            if whole and (after is None or after[0] != heading):
                out.append(line)
                current = None
                continue
            out.append(heading)
            current = heading
        out.append(row)
    return _join(out, had_trailing)


def search_unheading(text: str, *, clocks: bool = False) -> str:
    """Exact inverse of :func:`search_heading`.

    A *header* line is any line that is not itself a ``line:content`` data row
    and is immediately followed by at least one ``line:content`` data row; it
    is consumed (not re-emitted) and its text becomes the ``path`` prefix for
    the data rows that follow, until a non-data line appears. With ``clocks=True``
    a clock heading joins its clock rows, and the rows that kept their ``:``,
    without adding one.
    """
    lines, had_trailing = _split_keep_trailing(text)
    if not lines:
        return text
    out: list[str] = []
    current_path: str | None = None
    clock = False
    n = len(lines)
    i = 0
    while i < n:
        line = lines[i]
        data = _HEADING_ROW_RE.match(line)
        if current_path is not None and (data or (clock and _keeps_its_colon(line))):
            joined = clock and (line[0] == ":" or _CLOCK_ROW_RE.match(line))
            out.append(f"{current_path}{'' if joined else ':'}{line}")
            i += 1
            continue
        # Not a data row under an active header. Decide if THIS line is a new
        # header: it must not be a data row itself and must be followed by a
        # data row. If so, consume it as the path prefix (do not emit).
        if not data and i + 1 < n:
            clock = clocks and _opens_a_clock(line)
            if _HEADING_ROW_RE.match(lines[i + 1]) or (clock and _keeps_its_colon(lines[i + 1])):
                current_path = line
                i += 1
                continue
        # Plain passthrough line (or a stray data row with no header): emit it
        # verbatim and clear any active grouping.
        current_path = None
        out.append(line)
        i += 1
    return _join(out, had_trailing)


def search_dir_heading(text: str, *, backslash: bool = False) -> str:
    """Fold grep ``path:line:content`` rows by DIRECTORY.

    Consecutive rows whose path shares a parent directory collapse to that
    directory once (a header ending in ``/``), then ``base:line:content`` rows
    beneath it. Complements :func:`search_heading` for the ``grep -rn`` case
    where each file has one match. Exactly reversed by
    :func:`search_dir_unheading`. With ``backslash=True`` a ``\\`` also ends a
    directory (Windows tool output); pass the same flag to the inverse.
    Runs in Rust.
    """
    if not _crosses_into_rust(text):
        return text
    from headroom._core import lossless_search_dir_heading

    return cast(str, lossless_search_dir_heading(text, backslash))


def search_dir_unheading(text: str, *, backslash: bool = False) -> str:
    """Exact inverse of :func:`search_dir_heading` (same ``backslash`` flag)."""
    if not _crosses_into_rust(text):
        return text
    from headroom._core import lossless_search_dir_unheading

    return cast(str, lossless_search_dir_unheading(text, backslash))


def diff_strip_index(text: str) -> str:
    """Drop the ``index <sha>..<sha>`` line of each text file in a git diff (still applies).

    Only a ``diff --git`` header's line goes: where a text hunk follows it, or
    where an empty file is added or deleted and no body follows. Any other line
    keeps blob IDs nothing else holds: a binary file's, which ``git apply``
    needs, a nonempty file's under ``--irreversible-delete``, or one cut off
    before its body. An example header quoted in a commit message stays too, as
    message text follows it.
    """
    lines, had_trailing = _split_keep_trailing(text)
    if not lines:
        return text
    out: list[str] = []
    in_header = False
    for i, line in enumerate(lines):
        if line.startswith("diff --git "):
            in_header = True
        elif in_header:
            in_header = line.startswith(_GIT_EXTENDED_HEADERS)
            if _DIFF_INDEX_RE.match(line):
                following = "\n".join(lines[i + 1 : i + 4])
                if _DIFF_HUNK_START_RE.match(following) or (
                    (i + 1 == len(lines) or _DIFF_NO_BODY_RE.match(following))
                    and _is_empty_file_index(lines[i - 1], line)
                ):
                    continue
        out.append(line)
    return _join(out, had_trailing)


# A whole-line file path: optional ``./``/``../`` root, >=1 directory segment,
# then a basename. No whitespace or ':' (so grep ``path:line:content`` rows —
# handled by search_heading — are excluded). Directory-only lines (trailing '/')
# don't match (empty basename), which keeps the fold unambiguous. Markup is
# not a path either: no '<', '>' or ';' (``</body>``, ``&lt;/body&gt;``), and
# every directory segment holds a letter, digit or '_', so a template closer
# such as ``{{/if}}`` is not dir ``{{`` + base ``if}}``. Folded, those still
# round-trip, but the model reads broken markup and writes it back.
_PATH_ROW_RE = re.compile(
    r"^(?P<dir>(?:\.{0,2}/)?(?:(?=[^/]*\w)[^/\s:<>;]+/)+)(?P<base>[^/\s:<>;]+)$"
)
# The same with ``\`` also a separator, for the paths Windows tools print
# (ripgrep, PowerShell). Only for text known to be a listing: row by row a list of
# regexes (``id\d``, ``foo\tday.txt``) looks the same.
_PATH_ROW_BACKSLASH_RE = re.compile(
    r"^(?P<dir>(?:\.{0,2}/|\.{1,2}\\)?(?:(?=[^/\\]*\w)[^/\\\s:<>;]+[/\\])+)"
    r"(?P<base>[^/\\\s:<>;]+)$"
)


def path_heading(text: str, *, backslash: bool = False) -> str:
    """Fold a *pure* file-path listing (``find`` / ``ls -1`` / ``rg -l`` output)
    into heading form: each parent directory once on its own line (ending in
    ``/``), then the bare basenames beneath it.

    Every non-blank line must be a path row, and there must be >=2 of them.
    Text that merely holds path-shaped lines (a template's ``{{/if}}``
    closers, a ``N/A`` table column) passes through: folding it round-trips,
    but the model only sees the folded side and reads fragments.
    Reversibility is not assumed here — ``compact_lossless`` verifies the exact
    round-trip via :func:`path_unheading` and discards the fold on any mismatch.
    Complements ``search_heading``, which only handles the ``path:line:content``
    grep shape, not plain path lists.

    With ``backslash=True`` a ``\\`` also ends a directory, as in the paths that
    Windows tools print. Pass the same flag to :func:`path_unheading`.
    """
    row_re = _PATH_ROW_BACKSLASH_RE if backslash else _PATH_ROW_RE
    lines, had_trailing = _split_keep_trailing(text)
    matches = []
    for ln in lines:
        m = row_re.match(ln)
        if ln and not m:  # not a pure listing; stop at the first such line
            return text
        matches.append(m)
    if sum(1 for m in matches if m) < 2:
        return text
    out: list[str] = []
    current: str | None = None
    for line, m in zip(lines, matches):
        if m:
            d = m.group("dir")
            if d != current:
                out.append(d)
                current = d
            out.append(m.group("base"))
        else:  # blank line inside/around the listing
            out.append(line)
            current = None
    return _join(out, had_trailing)


def path_unheading(text: str, max_chars: int | None = None, *, backslash: bool = False) -> str:
    """Exact inverse of :func:`path_heading`.

    A *header* is a line ending in ``/`` immediately followed by a basename row
    (a non-empty line with no ``/``); it is consumed and re-prefixed onto each
    following basename row until a blank line or another header. ``backslash``
    must match the flag the fold was made with (``\\`` then counts as ``/``).
    ``max_chars`` bounds the output as in :func:`expand_runs`; without it, one
    long header can be copied onto every row after it.

    Text whose every line ends in ``\\r\\n`` (the fold :func:`compact_lossless`
    gives a ``\\r\\n`` listing) is decoded as its ``\\n`` form, and each line
    gets its ``\\r`` back.
    """
    if _all_crlf(text):
        lf = _path_unheading(text.replace("\r\n", "\n"), max_chars, backslash, newline=2)
        return lf.replace("\n", "\r\n")
    return _path_unheading(text, max_chars, backslash, newline=1)


def _path_unheading(text: str, max_chars: int | None, backslash: bool, *, newline: int) -> str:
    """:func:`path_unheading` once the ``\\r\\n`` line endings are handled.

    ``newline`` is what each output newline will cost in the returned text.
    """
    seps = ("/", "\\") if backslash else ("/",)
    lines, had_trailing = _split_keep_trailing(text)
    if not lines:
        return text
    is_base = [ln != "" and "/" not in ln and not (backslash and "\\" in ln) for ln in lines]
    budget = _OutputBudget(max_chars, had_trailing, newline)
    out: list[str] = []
    current: str | None = None
    n = len(lines)
    i = 0
    while i < n:
        line = lines[i]
        if current is not None and is_base[i]:
            budget.take(len(current) + len(line) + newline)
            out.append(current + line)
            i += 1
            continue
        if line.endswith(seps) and i + 1 < n and is_base[i + 1]:
            current = line
            i += 1
            continue
        current = None
        budget.take(len(line) + newline)
        out.append(line)
        i += 1
    return _join(out, had_trailing)


def rust_lossless_pass(content: str, content_type: str) -> tuple[str, str | None]:
    """The Rust live zone's lossless pass for ``content_type``.

    The exact folds chained (or, for a JSON array, the verified csv-schema
    table); no terminal cleanup. Returns ``(text, strategy)``, or
    ``(content, None)`` when nothing applies or
    ``HEADROOM_LOSSLESS_COMPACTION`` is off.
    """
    if not content or not _lossless_compaction_enabled() or not _crosses_into_rust(content):
        return content, None
    from headroom._core import compact_lossless as _rust_compact_lossless

    out, strategy = _rust_compact_lossless(content, content_type)
    return cast(str, out), cast("str | None", strategy)


def terminal_cleanup(content: str) -> str | None:
    """``content`` without the colour codes, titles and cursor toggles a
    terminal never shows, or ``None`` when nothing changes, the input holds
    an effect the cleanup does not model (a bare ``\\r``, backspace, cursor
    movement), or ``HEADROOM_LOSSLESS_COMPACTION`` is off. Runs in Rust.

    Not lossless: the removed bytes cannot be restored. Callers run it only
    on output of a shell command that :func:`command_allows_cleanup` allows,
    and never in byte-exact mode (``HEADROOM_LOSSLESS``). The router does so
    only for small shell results: its large path compresses through a
    content-keyed cache that never sees the command, so it keeps colour
    codes there. The Rust live zone, which has the command, cleans at any
    size."""
    if not content or not _lossless_compaction_enabled() or not _crosses_into_rust(content):
        return None
    from headroom._core import terminal_cleanup as _rust_terminal_cleanup

    return cast("str | None", _rust_terminal_cleanup(content))


def command_allows_cleanup(command: str) -> bool:
    """Whether the output of shell ``command`` may get :func:`terminal_cleanup`:
    an allowlisted build, test or lint run (``cargo build``, ``pytest``, ...)
    whose later pipe stages only filter it. The rule lives in Rust
    (``transforms::terminal_command``), shared with the live zone."""
    if not _crosses_into_rust(command):
        return False
    from headroom._core import terminal_command_allows_cleanup

    return bool(terminal_command_allows_cleanup(command))


def _crosses_into_rust(text: str) -> bool:
    """Whether ``text`` can be passed to a Rust step. A lone surrogate (which
    ``json.loads`` keeps from an escaped ``\\ud800`` in tool arguments or
    output) is not valid UTF-8, so the binding would raise; such text is left
    as it is instead."""
    if text.isascii():
        return True
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _smaller(candidate: str, original: str) -> bool:
    return len(candidate) < len(original)


def _all_crlf(text: str) -> bool:
    """Every ``\\n`` in ``text`` ends a ``\\r\\n``, and there is at least one."""
    return "\r\n" in text and text.count("\n") == text.count("\r\n")


#: Env kill-switch for every fold in this module. Read per call (not cached at
#: import) so the proxy's live ``POST /admin/runtime-env`` hot-sync applies
#: without a restart, matching how the output-shaper switches behave.
_LOSSLESS_COMPACTION_ENV = "HEADROOM_LOSSLESS_COMPACTION"


def _lossless_compaction_enabled() -> bool:
    raw = os.environ.get(_LOSSLESS_COMPACTION_ENV)
    if raw is None:
        return True
    return raw.strip().lower() not in ("0", "false", "no", "off")


def compact_lossless(content: str, kind: str, *, listing: bool = False) -> str:
    """Dispatch format-native lossless compaction by ``kind``.

    ``kind`` in {'log', 'search', 'diff', 'text', 'config'}. For reversible kinds the
    round-trip is verified internally; if verification fails or the result is
    not smaller, the original content is returned unchanged. Never raises;
    unknown kinds pass through.

    ``listing=True`` says the content is known to be a file listing (the command
    printed one), which lets the ``paths`` fold read ``\\`` as a separator.

    Set ``HEADROOM_LOSSLESS_COMPACTION=0`` to disable every fold here while
    leaving the rest of the pipeline (Kompress, SmartCrusher, CCR) active. The
    folds are byte-reversible, but the model only ever sees the folded side and
    must reconstruct the original shape itself, which costs output tokens on
    reasoning models. Operators need to be able to turn that off without
    resorting to ``--no-optimize`` (which disables all compression).

    A path listing or diff whose every line ends in ``\\r\\n`` (output that went
    through a PowerShell pipeline) is folded as ``\\n`` text and given its
    ``\\r`` back: those folds match whole lines, and a trailing ``\\r`` stops
    them from matching any. The mapping is exact when no ``\\n`` stands alone.
    The other folds already fold such text as it is, and their inverses read
    what they return.
    """
    if not content or not _lossless_compaction_enabled():
        return content
    if kind in ("paths", "diff") and _all_crlf(content):
        folded = _compact_lossless(content.replace("\r\n", "\n"), kind, listing)
        candidate = folded.replace("\n", "\r\n")
        return candidate if _smaller(candidate, content) else content
    return _compact_lossless(content, kind, listing)


def _compact_lossless(content: str, kind: str, listing: bool) -> str:
    """:func:`compact_lossless` once the ``\\r\\n`` line endings are handled."""
    try:
        if kind == "log":
            # Exact run-collapse only: colour codes stay (a log read from a
            # file may hold them as content; see ``terminal_cleanup``).
            candidate = collapse_runs(content)
            if expand_runs(candidate, len(content)) != content:
                return content
            return candidate if _smaller(candidate, content) else content

        if kind == "search":
            # Two independent folds; keep the smaller that round-trips exactly.
            # search_heading factors a repeated FILE (many matches in one file);
            # search_dir_heading factors a repeated DIRECTORY (one match each
            # across many files in a dir — the grep -rn case the file fold misses).
            whole = search_heading(content, clocks=True)
            if search_unheading(whole, clocks=True) == content and _smaller(whole, content):
                best = whole
            else:
                best = content
                if _CLOCK_ROW_RE.search(content):
                    # No clock stays whole, so main's fold competes as on main: a split
                    # clock, or a grep row that reads as one, beats no fold, as the rows
                    # would go on to the lossy search and log compressors, which drop
                    # records.
                    candidate = search_heading(content)
                    if _smaller(candidate, best) and search_unheading(candidate) == content:
                        best = candidate
            folds: list[tuple[str, Callable[[str], str]]] = [
                (search_dir_heading(content), search_dir_unheading),
            ]
            if "\\" in content:
                # Windows tools (ripgrep, Claude Code's Grep) separate path parts
                # with "\". An extra candidate, not a replacement: on mixed
                # ``a/b\c.py`` rows the "/"-only fold can still be the smaller.
                folds.append(
                    (
                        search_dir_heading(content, backslash=True),
                        partial(search_dir_unheading, backslash=True),
                    )
                )
            for candidate, inverse in folds:
                if inverse(candidate) == content and _smaller(candidate, best):
                    best = candidate
            return best

        if kind == "paths":
            # Pure path listings (find/ls -1/rg -l): fold repeated parent dirs.
            # As in "search", the "\" fold for Windows paths is an extra
            # candidate and the smallest exact round-trip wins.
            best = content
            for backslash in (False, True) if listing and "\\" in content else (False,):
                candidate = path_heading(content, backslash=backslash)
                # Size first: text that is not a pure listing comes back
                # unchanged, and decoding it would copy a line that ends in a
                # separator onto every row after it.
                if not _smaller(candidate, best):
                    continue
                if path_unheading(candidate, len(content), backslash=backslash) == content:
                    best = candidate
            return best

        if kind == "diff":
            # Purely subtractive of non-semantic bookkeeping lines; the
            # remaining hunks still apply. No exact inverse needed.
            candidate = diff_strip_index(content)
            return candidate if _smaller(candidate, content) else content

        if kind == "text":
            # Collapse blank-line runs; reversible against itself.
            candidate = collapse_runs(content)
            if expand_runs(candidate, len(content)) != content:
                return content
            return candidate if _smaller(candidate, content) else content

        if kind == "config":
            # Structured config (YAML/TOML/INI): single-line runs first, then
            # repeated multi-line stanzas. Inverse applies in reverse order.
            # The block inverse must reproduce the run-collapsed text, which
            # can be longer than the content (a run marker outgrows a short
            # repeated line), so each inverse is bounded by its own target.
            collapsed = collapse_runs(content)
            candidate = fold_repeated_blocks(collapsed)
            unfolded = unfold_repeated_blocks(candidate, len(collapsed))
            if expand_runs(unfolded, len(content)) != content:
                return content
            return candidate if _smaller(candidate, content) else content
    except _ExpansionLimitExceeded:
        # The input itself carried marker lines asking for more lines than it
        # has, so the fold cannot round-trip; leave the content as it is.
        return content
    except Exception as e:
        # The exception text can quote the content, so no level logs it;
        # describe_exception keeps only types and code locations.
        logger.warning(
            "Lossless compaction (%s) failed (%s) on %d chars; leaving content as-is",
            kind,
            safe_id(e),
            len(content),
        )
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("Lossless compaction failure detail: %s", describe_exception(e))
        return content
    return content
