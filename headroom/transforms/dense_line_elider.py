"""Elide dense machine-generated lines (minified JS/CSS, base64, RSC payloads).

Tool outputs that dump a fetched web page, a bundled asset or an encoded blob
arrive as a few very long lines with almost no whitespace. None of the
structural compressors can do anything with them: they are not code an AST
walker can prune, not a log, not a table, and the HTML extractor returns the
whole thing (or nothing) once the page is mostly ``<script>``. The result is a
multi-thousand-token block that rides through the router at ratio 1.0.

This module keeps a head and a tail of each such line and replaces the middle
with a one-line marker. It is deliberately dumb: a line is "dense" when it is
long AND has a tiny fraction of spaces. Prose, code, logs, JSON with any
indentation, CSV and markdown all have far more than 6% spaces, so they are
never touched, a JSON-shaped line is left to SmartCrusher, and a lone dense
value (JWT, signed URL, PATH) is below the per-block minimum. Measured on a replayed Codex web-research session against the
installed 0.37.0 wheel: novel savings went from 7.2% to 25.1% of new input, on
top of (not instead of) what the router already removed.
"""

from __future__ import annotations

import re
from collections import Counter

MIN_LINE_CHARS = 300
MAX_SPACE_RATIO = 0.06
# Chinese, Japanese and Thai prose puts no spaces between words, so a long
# paragraph passes the space test. Minified assets, base64 and RSC payloads are
# almost entirely ASCII, so a line with more non-ASCII than this is text, even
# when HTML markup or long URLs around the prose make up most of the line.
MAX_NON_ASCII_RATIO = 0.1
# A single dense line (a JWT, a signed URL, a PATH, an RSA modulus) is a value
# the agent asked for, not a dump: a block is only elided when its dense lines
# add up to at least this many chars. Real bundle dumps are tens of KB.
MIN_DENSE_TOTAL_CHARS = 2000
HEAD_CHARS = 160
TAIL_CHARS = 80


# Long filenames leave little space between columns in ls and grep output.
# Require path punctuation so space-separated chunks of an encoding still qualify
# for elision. A source reference can include a git ref and a line range.
_PATH_TOKEN = re.compile(r"(?:[\w.-]+:)?[\w.@+~/\\-]+(?::[\d,-]+)?")
# A wide CSV row has many short cells and none of the syntax that minified code,
# markup or key=value dumps carry.
MIN_CSV_CELLS = 8
_CODE_SYNTAX = frozenset("{}()[]<>;=")


def _is_csv_row(line: str) -> bool:
    """One pass, constant memory; a quoted field counts at its original width."""
    cells = 1
    width = 0
    quoted = False
    i = 0
    while i < len(line):
        ch = line[i]
        i += 1
        width += 1
        if width >= MIN_LINE_CHARS:
            return False
        if quoted:
            if ch == '"':
                if line[i : i + 1] == '"':
                    i += 1
                    width += 1
                else:
                    quoted = False
        elif ch == '"':
            quoted = True
        elif ch == ",":
            cells += 1
            width = 0
        elif ch in _CODE_SYNTAX:
            return False
    return cells >= MIN_CSV_CELLS


def _csv_line_indices(lines: list[str]) -> set[int]:
    """Lines of CSV records, where a quoted field may span physical lines."""
    kept: set[int] = set()
    i = 0
    while i < len(lines):
        end = i
        open_quote = lines[i].count('"') & 1
        while open_quote and end + 1 < len(lines):
            end += 1
            open_quote ^= lines[end].count('"') & 1
        if _is_csv_row("\n".join(lines[i : end + 1])):
            kept.update(range(i, end + 1))
        i = end + 1
    return kept


def _looks_like_wrapped_base64(tokens: list[str]) -> bool:
    width = len(tokens[0])
    last = tokens[-1]
    if width not in (64, 76) or len(last) > width or len(last) % 4:
        return False
    if not re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", last) or not all(
        len(t) == width and re.fullmatch(r"[A-Za-z0-9+/]+", t) for t in tokens[:-1]
    ):
        return False
    if last.endswith("=") or not all(t.startswith("/") for t in tokens):
        return True

    # A repeated directory followed by its parent also ends in a short
    # prefix. A solid RGB or grayscale buffer repeats one Base64 quartet.
    first = tokens[0]
    if not first.startswith(last) or any(t != first for t in tokens[:-1]):
        return False
    return first == first[:4] * (width // 4)


def _is_path_list(line: str) -> bool:
    tokens = line.split()
    if len(tokens) < 4 or _looks_like_wrapped_base64(tokens):
        return False
    names = 0
    absolute: Counter[tuple[str, str]] = Counter()
    for token in tokens:
        name = token.strip("`'\"()[],;:")
        if not _PATH_TOKEN.fullmatch(name):
            continue
        if "." in name or "\\" in name or ("/" in name and ("-" in name or "_" in name)):
            names += 1
        elif name.startswith("/"):
            root, _, rest = name[1:].partition("/")
            if root and rest:
                absolute[root, rest] += 1

    # Repeated Base64 chunks can look like one absolute path. Require two
    # distinct paths sharing a root or suffix, then count every occurrence.
    roots = Counter(root for root, _ in absolute)
    suffixes = Counter(rest for _, rest in absolute)
    names += sum(
        count for (root, rest), count in absolute.items() if roots[root] > 1 or suffixes[rest] > 1
    )
    return names >= 0.8 * len(tokens)


def is_dense_line(line: str) -> bool:
    """True when ``line`` is long, nearly whitespace-free, and not JSON-shaped.

    A compact JSON value (or a run of them) on one line is also nearly
    whitespace-free, but that is SmartCrusher's job and it does it losslessly;
    the elider must never pre-empt it.
    """
    n = len(line)
    # Tabs: TSV / ``psql -A`` rows pass the space ratio but are data the agent
    # asked for; minified assets and encoded blobs never carry tabs.
    if n < MIN_LINE_CHARS or "\t" in line or (line.count(" ") / n) >= MAX_SPACE_RATIO:
        return False
    if not line.isascii() and n - len(line.encode("ascii", "ignore")) > n * MAX_NON_ASCII_RATIO:
        return False
    stripped = line.strip()
    if stripped[:1] in "{[" and stripped[-1:] in "}]":
        return False
    # A label can precede compact JSON. Eliding that line would silently
    # rewrite its values even when the JSON record guard skipped Kompress.
    from .recursive_json import scan_json_documents

    spans, complete = scan_json_documents(line)
    return complete and not spans and not _is_path_list(stripped)


def elide_dense_lines(text: str) -> tuple[str, int]:
    """Return ``(text_with_dense_lines_elided, lines_elided)``.

    Byte-identical to the input (and ``0``) when no line is dense, so callers
    can use ``elided != text`` as the "did anything" signal. Line endings are
    preserved: the split is on ``"\\n"`` only, so ``"\\r"`` stays on its line.
    """
    if len(text) < MIN_LINE_CHARS:
        return text, 0
    lines = text.split("\n")
    dense = {i for i, line in enumerate(lines) if is_dense_line(line)}
    if sum(len(lines[i]) for i in dense) < MIN_DENSE_TOTAL_CHARS:
        return text, 0
    dense -= _csv_line_indices(lines)
    if sum(len(lines[i]) for i in dense) < MIN_DENSE_TOTAL_CHARS:
        return text, 0
    out: list[str] = []
    n_elided = 0
    for i, line in enumerate(lines):
        if i in dense:
            omitted = len(line) - HEAD_CHARS - TAIL_CHARS
            out.append(
                f"{line[:HEAD_CHARS]} ...[{omitted} chars of dense "
                f"machine-generated content elided]... {line[-TAIL_CHARS:]}"
            )
            n_elided += 1
        else:
            out.append(line)
    if n_elided == 0:
        return text, 0
    return "\n".join(out), n_elided
