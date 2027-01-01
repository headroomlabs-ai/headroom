"""Tabular-text compressor: bridges CSV/TSV/markdown tables to SmartCrusher.

Raw tabular *text* (CSV/TSV files, markdown tables, fixed-width tables) has no
native compressor — it would otherwise fall through to plain-text Kompress,
ignoring its row/column structure. This module parses tabular text into a JSON
array of records and routes it through the existing, battle-tested
`SmartCrusher`, which already does lossless ``csv-schema`` compaction first and
lossy row-drop with reversible ``<<ccr:HASH>>`` markers as a fallback.

No new compression algorithm and no new CCR plumbing live here — only the
text→records bridge.
"""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass

from .content_detector import ContentType, detect_content_type

# Mirrors content_detector's separator-cell pattern (e.g. ``| --- | :--: |``)
# plus psql-style ``----+------+----`` separator lines and ``(N rows)`` footers.
_MD_SEP_CELL = re.compile(r"^:?-{2,}:?$")
_PSQL_SEP_LINE = re.compile(r"^\s*-+(?:\+-+)+\s*$")
_TABLE_FOOTER_LINE = re.compile(r"^\s*\((\d+)\s+rows?\)\s*$", re.IGNORECASE)
# What psql right-aligns: numbers, including ``money`` (``-$1,234.50``).
_PSQL_NUMERIC_CELL = re.compile(
    r"[-+]?[$€£¥]?[-+]?(?:\d[\d,]*(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|NaN|[-+]?Infinity"
)


# ─── Public dataclasses (mirror SearchCompressor / LogCompressor surface) ────


@dataclass
class TabularCompressorConfig:
    """Configuration for tabular-text compression."""

    # Pass-through to SmartCrusher's lossless renderer.
    compaction_format: str = "csv-schema"
    # Only keep SmartCrusher's output if it is strictly smaller than the
    # original tabular text (already-compact CSV may not benefit losslessly).
    min_savings_chars: int = 1


@dataclass
class TabularCompressionResult:
    """Result of tabular-text compression."""

    compressed: str
    original: str
    was_modified: bool
    fmt: str  # "csv" | "markdown" | "fixed_width"
    rows: int
    columns: int
    strategy: str = "tabular"

    @property
    def compression_ratio(self) -> float:
        if not self.original:
            return 0.0
        return len(self.compressed) / len(self.original)


# ─── Parsers (text → headers + rows) ─────────────────────────────────────────


def parse_csv(content: str, delimiter: str = ",") -> tuple[list[str], list[list[str]]]:
    """Parse delimited text via the stdlib csv reader.

    Returns no rows when the reader refuses the text. Strict mode catches a
    preview cut off inside a quoted field even if the row still has the expected
    width. Another limit is ``csv.field_size_limit``, 128 KB per cell by default: a single
    pasted document or base64 blob in one column raises
    ``Error: field larger than field limit (131072)`` for the whole file.
    Raising that limit is process-global state a library should not be setting
    on its host, so the table is treated as non-tabular instead and the caller
    passes the text through verbatim, as it already does for a ragged table.
    """
    reader = csv.reader(io.StringIO(content), delimiter=delimiter, strict=True)
    try:
        parsed = [row for row in reader if row and not (len(row) == 1 and not row[0].strip())]
    except csv.Error:
        return [], []
    # Trim all-blank rows at both ends, but keep interior ones so the row
    # count survives, like spreadsheet_ingest._rows_to_csv. One pass and one
    # slice: popping index 0 per leading blank row is quadratic. An interior
    # all-blank row is normalized to empty cells, so a whitespace-only row and
    # an empty row compress the same.
    filled = [i for i, row in enumerate(parsed) if any(cell.strip() for cell in row)]
    if not filled:
        return [], []
    parsed = [
        row if any(cell.strip() for cell in row) else [""] * len(row)
        for row in parsed[filled[0] : filled[-1] + 1]
    ]
    headers = [h.strip() for h in parsed[0]]
    return headers, parsed[1:]


def _parse_psql_table(content: str) -> tuple[list[str], list[list[str]]] | None:
    """Parse an aligned ``psql`` pipe table (header + ``----+----`` + rows + optional ``(N rows)``).

    Returns ``None`` unless the input positively matches the structural ``psql``
    envelope (separator at line 1 with matching column count), leaving ordinary
    pipe-delimited CSV files on the untouched :func:`parse_csv` path so quoted
    newlines and edge whitespace are never altered.

    Also returns ``None`` (so the caller passes the text through) when the
    separator sits inside a quoted CSV field opened on the header line, when a
    row carries a psql continuation marker (``+`` or ``.`` in place of the pad
    space before ``|``, or a trailing ``+``), or when an ``(N rows)`` footer
    disagrees with the parsed row count.
    """
    lines = [ln for ln in content.replace("\r\n", "\n").split("\n") if ln.strip()]
    if len(lines) < 3 or not _PSQL_SEP_LINE.match(lines[1]):
        return None
    # A quote opened on the header line swallows the separator into a CSV
    # field: the reader then needs both lines for its first record.
    reader = csv.reader(io.StringIO("\n".join(lines[:2])), delimiter="|")
    try:
        next(reader)
    except csv.Error:
        return None
    if reader.line_num != 1:
        return None
    headers = [c.strip() for c in lines[0].split("|")]
    sep_cols = lines[1].count("+") + 1
    if len(headers) < 2 or len(headers) != sep_cols:
        return None
    body = lines[2:]
    declared: int | None = None
    footer = _TABLE_FOOTER_LINE.match(body[-1])
    if footer:
        declared = int(footer.group(1))
        body = body[:-1]
    if not body:
        return None
    raw_rows = [ln.split("|") for ln in body]
    if any(len(r) != len(headers) for r in raw_rows):
        return None
    # psql pads every cell with a space on both sides of ``|``; a value that
    # wraps onto the next line puts ``+`` (or ``.`` in wrapped mode) before
    # the ``|`` instead, and wrapped mode starts the continuation with ``.``
    # after it. Joining those lines back is not supported, so leave the
    # table verbatim.
    if any(
        not all(cell.endswith(" ") for cell in raw[:-1])
        or any(cell and not cell.startswith(" ") for cell in raw[1:])
        for raw in raw_rows
    ):
        return None
    if declared is not None and declared != len(raw_rows):
        return None
    # A trailing ``+`` in the last column is either a continuation marker or a
    # literal value such as ``C++``. A continuation adds a physical row, so a
    # matching footer rules it out; without a footer, stay conservative.
    if declared is None and any(raw[-1].rstrip().endswith("+") for raw in raw_rows):
        return None
    # Each separator segment spans a column's display width plus its two pad
    # spaces.
    widths = [len(seg.strip()) - 2 for seg in lines[1].split("+")]
    columns = [
        _psql_column_values(list(col), width=widths[i], last=i == len(headers) - 1)
        for i, col in enumerate(zip(*raw_rows))
    ]
    if any(col is None for col in columns):
        return None
    return headers, [list(row) for row in zip(*columns)]


def _psql_column_values(cells: list[str], *, width: int, last: bool) -> list[str] | None:
    """Remove psql's display padding from one column's raw cells.

    psql writes one pad space after ``|``, left-aligns text and right-aligns
    numbers to the column's display ``width``, then right-pads every column
    but the last. So after the single pad space, a leading space is data
    (`` C++``) unless the column is right-aligned: every value then fills the
    display width exactly. Trailing spaces in the last column are data too;
    in other columns they cannot be told from the padding and are dropped.
    Returns ``None`` when the padding cannot be told from the data.
    """
    values = [c[1:] if c.startswith(" ") else c for c in cells]
    if not last:
        values = [v.rstrip(" ") for v in values]
    # psql pads with ASCII spaces only; other whitespace (U+00A0) is data.
    stripped = [v.lstrip(" ") for v in values]
    if stripped == values:
        return values
    # A value narrower than the display width is left-aligned text: its
    # leading spaces are data.
    if any(v and len(v) != width for v in values):
        return values
    # Every value fills the width: the leading spaces are right-alignment
    # padding for a number, and indistinguishable from data otherwise.
    if all(s == "" or _PSQL_NUMERIC_CELL.fullmatch(s) for s in stripped):
        return stripped
    return None


def parse_markdown_table(content: str) -> tuple[list[str], list[list[str]]]:
    """Parse a markdown table, dropping the ``|---|`` separator row."""

    def split_row(row: str) -> list[str]:
        return [c.strip() for c in row.strip().strip("|").split("|")]

    def is_separator(row: str) -> bool:
        cells = [c for c in split_row(row) if c]
        return len(cells) >= 2 and all(_MD_SEP_CELL.match(c) for c in cells)

    lines = [ln for ln in content.split("\n") if ln.strip() and "|" in ln]
    if len(lines) < 2:
        return [], []
    headers = split_row(lines[0])
    body_lines = lines[1:]
    if body_lines and is_separator(body_lines[0]):
        body_lines = body_lines[1:]
    rows = [split_row(ln) for ln in body_lines]
    return headers, rows


def parse_fixed_width(content: str) -> tuple[list[str], list[list[str]]]:
    """Parse whitespace-aligned columns by character position.

    A gutter is a run of two or more positions that are blank on every line,
    so a column is a run of positions where some line has text, and a single
    space inside it (``First Name``, ``Alice Brown``) stays inside the cell.
    Splitting on runs of spaces instead would let a narrow gutter merge two
    cells while a double space inside another cell splits it, leaving the cell
    count right and the values under the wrong columns. Returns no rows when
    the text does not fit that grid: a header cell that is empty or holds a 2+
    space gap means two columns were only one space apart somewhere, so the
    caller passes the text through.

    The occupied positions are collected from the characters actually present,
    so the cost is the input length, not rows x longest row.
    """
    lines = [ln.rstrip() for ln in content.split("\n") if ln.strip()]
    if len(lines) < 2 or any("\t" in ln for ln in lines):
        return [], []
    width = max(len(ln) for ln in lines)
    occupied = bytearray(width)
    for ln in lines:
        for i, ch in enumerate(ln):
            if ch != " ":
                occupied[i] = 1
    spans: list[tuple[int, int]] = []
    start = -1
    blank_run = 0
    for i in range(width + 2):
        filled = i < width and occupied[i]
        if filled:
            if start < 0:
                start = i
            blank_run = 0
            continue
        blank_run += 1
        if start >= 0 and blank_run == 2:
            spans.append((start, i - 1))
            start = -1
    if start >= 0:
        spans.append((start, width))

    def cells(ln: str) -> list[str]:
        return [ln[a:b].strip() for a, b in spans]

    headers = cells(lines[0])
    if any(not h or "  " in h for h in headers):
        return [], []
    return headers, [cells(ln) for ln in lines[1:]]


def to_records(headers: list[str], rows: list[list[str]]) -> list[dict[str, str]]:
    """Zip headers with each row into dicts, padding/truncating to width."""
    if not headers:
        return []
    width = len(headers)
    records: list[dict[str, str]] = []
    for row in rows:
        padded = (row + [""] * width)[:width]
        records.append({headers[i]: padded[i] for i in range(width)})
    return records


def parse_tabular(
    content: str,
) -> tuple[list[str], list[list[str]], str] | None:
    """Detect the tabular format and parse to (headers, rows, fmt).

    Returns ``None`` if the content is not tabular.
    """
    detection = detect_content_type(content)
    if detection.content_type is not ContentType.TABULAR:
        return None

    fmt = detection.metadata.get("format", "csv")
    if fmt == "git_status":
        # Status headings and state/path entries are structured control data,
        # but not a rectangular table; never reinterpret them as CSV rows.
        return None
    if fmt == "markdown":
        headers, rows = parse_markdown_table(content)
    elif fmt == "fixed_width":
        headers, rows = parse_fixed_width(content)
    else:
        delimiter = detection.metadata.get("delimiter", ",")
        if delimiter == "|":
            psql_parsed = _parse_psql_table(content)
            if psql_parsed is not None:
                headers, rows = psql_parsed
            else:
                headers, rows = parse_csv(content, delimiter)
        else:
            headers, rows = parse_csv(content, delimiter)

    if not headers or not rows:
        return None
    # Ragged tables (rows whose cell count differs from the header count)
    # can't be zipped into records without shifting values under the wrong
    # column — a compressed table must never state facts the original
    # didn't (#1652). Treat them as non-tabular and pass through verbatim.
    width = len(headers)
    if any(len(row) != width for row in rows):
        return None
    # Repeated header names (a SQL join's `id,name,id,name`, or blank markdown
    # header cells) collide as record keys: each row keeps only the last
    # column of each name, and the others are dropped. Pass through verbatim.
    if len(set(headers)) != width:
        return None
    # A table like GNU `ls -l` has no usable column grid and can come back as
    # one cell per line. That is not a table; leave it verbatim.
    if fmt == "fixed_width" and width < 2:
        return None
    return headers, rows, fmt


# ─── Compressor (text → records → SmartCrusher) ──────────────────────────────


def _decode_hoisted_table(encoded: str) -> tuple[list[str], list[list[str]]] | None:
    """Decode a ``# const: {...}`` + CSV hoisted table back to ``(headers, rows)``."""
    prefix = "# const: "
    if not encoded.startswith(prefix) or "\n" not in encoded:
        return None
    meta_line, csv_body = encoded.split("\n", 1)
    try:
        meta = json.loads(meta_line[len(prefix) :])
    except ValueError:
        return None
    if not isinstance(meta, dict):
        return None
    columns = meta.get("columns")
    const_map = meta.get("const")
    if not isinstance(columns, list) or not isinstance(const_map, dict):
        return None
    try:
        parsed = list(csv.reader(io.StringIO(csv_body)))
    except csv.Error:
        return None
    if len(parsed) < 2:
        return None
    varying_headers = parsed[0]
    varying_rows = parsed[1:]
    expected_varying = [c for c in columns if c not in const_map]
    if varying_headers != expected_varying:
        return None
    var_pos = {name: i for i, name in enumerate(varying_headers)}
    rebuilt: list[list[str]] = []
    for vrow in varying_rows:
        if len(vrow) != len(varying_headers):
            return None
        rebuilt.append(
            [const_map[col] if col in const_map else vrow[var_pos[col]] for col in columns]
        )
    return list(columns), rebuilt


def _hoist_constant_columns(headers: list[str], rows: list[list[str]]) -> str | None:
    """Losslessly compact a table by hoisting columns identical on every row.

    Emits a self-delimiting JSON metadata line preserving full column order and
    exact constant values (safely escaping commas, ``=``, and newlines), followed
    by a compact CSV of only the varying columns. Self-verifies round-trip
    equality against ``(headers, rows)`` before returning.
    """
    if len(rows) < 3 or len(headers) < 2:
        return None
    const_map: dict[str, str] = {}
    varying_idx: list[int] = []
    for idx, col_name in enumerate(headers):
        first_val = rows[0][idx]
        if all(r[idx] == first_val for r in rows[1:]):
            const_map[col_name] = first_val
        else:
            varying_idx.append(idx)
    if not const_map or not varying_idx:
        return None

    # Avoid emitting unquoted bare CR in CSV varying cells.
    if any("\r" in r[i] for r in rows for i in varying_idx):
        return None

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([headers[i] for i in varying_idx])
    for r in rows:
        writer.writerow([r[i] for i in varying_idx])
    meta_json = json.dumps(
        {"columns": headers, "const": const_map},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    # Drop only the writer's final line terminator: a trailing space in the
    # last varying cell is data.
    varying_csv = buf.getvalue().removesuffix("\n")
    encoded = f"# const: {meta_json}\n{varying_csv}"
    decoded = _decode_hoisted_table(encoded)
    if decoded != (headers, rows):
        return None
    return encoded


class TabularCompressor:
    """Compresses tabular text by bridging it through SmartCrusher and lossless
    constant-column hoisting, keeping whichever valid form is smaller.

    Public surface mirrors the other content-type compressors so the router
    and tests treat it uniformly.
    """

    def __init__(self, config: TabularCompressorConfig | None = None) -> None:
        self.config = config or TabularCompressorConfig()

    def compress(
        self,
        content: str,
        context: str = "",
        bias: float = 1.0,
    ) -> TabularCompressionResult:
        parsed = parse_tabular(content)
        if parsed is None:
            return TabularCompressionResult(
                compressed=content,
                original=content,
                was_modified=False,
                fmt="unknown",
                rows=0,
                columns=0,
            )

        headers, rows, fmt = parsed
        records = to_records(headers, rows)
        json_str = json.dumps(records, ensure_ascii=False)

        # Lazy import keeps the Rust dependency off the import path until a
        # tabular payload actually arrives.
        from .smart_crusher import SmartCrusher

        crusher = SmartCrusher(
            with_compaction=True,
            compaction_format=self.config.compaction_format,
        )
        result = crusher.crush(json_str, context, bias)

        best_text = result.compressed if result.was_modified else content
        best_strategy = result.strategy or "tabular"

        hoisted = _hoist_constant_columns(headers, rows)
        if hoisted is not None and len(hoisted) < len(best_text):
            best_text = hoisted
            best_strategy = "tabular_const_hoist"

        # Compare best candidate against the original *tabular text*.
        savings = len(content) - len(best_text)
        if best_text == content or savings < self.config.min_savings_chars:
            return TabularCompressionResult(
                compressed=content,
                original=content,
                was_modified=False,
                fmt=fmt,
                rows=len(rows),
                columns=len(headers),
            )

        return TabularCompressionResult(
            compressed=best_text,
            original=content,
            was_modified=True,
            fmt=fmt,
            rows=len(rows),
            columns=len(headers),
            strategy=best_strategy,
        )


__all__ = [
    "TabularCompressor",
    "TabularCompressorConfig",
    "TabularCompressionResult",
    "parse_csv",
    "parse_markdown_table",
    "parse_fixed_width",
    "parse_tabular",
    "to_records",
]
