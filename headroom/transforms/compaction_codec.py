"""Inverse decoder for SmartCrusher's ``csv-schema`` densification format.

SmartCrusher (the Rust ``compaction`` module) renders a JSON array of objects
as a ``[N]{name:type,...}`` header followed by CSV records, or as a
``__buckets:`` block of such tables. For a **live agent** that never wants
removal/CCR, that text must be programmatically reversible so callers can:

  1. **Verify losslessness** — decode the densified text and compare it to
     the original (the guarantee behind ``compress(mode="agent")``).
  2. **Re-expand on demand** — a consumer expecting the original ``[{...}]``
     shape can call :func:`expand_compacted` instead of parsing the dense form.

The wire grammar is specified once, in the module doc of
``crates/headroom-core/src/transforms/smart_crusher/compaction/formatter.rs``
("csv-schema wire grammar"). This module implements exactly that grammar, as
does the Rust decoder (``compaction/verify.rs``); the shared fixtures in
``tests/parity/fixtures/compaction_codec/`` hold both to the same answers,
``None`` included.

:func:`expand_compacted` is total: it returns exactly the array the text
encodes — JSON types and object key order included, numbers as
``json.loads`` reads them — or ``None``. It never returns a partial or
guessed value and never raises on malformed input. Text holding a removal
marker (``<<ccr:``, ``__dropped:``, ``_ccr_dropped``,
``Retrieve more: hash=``) anywhere decodes to ``None``.

Cell contract, by example (bare = unquoted CSV cell):

==================  ==========================  ============================
Original value      Rendered cell               Decoded back to
==================  ==========================  ============================
missing key         bare empty cell             key omitted from the dict
JSON ``null``       bare ``null``               ``None``
``""`` (empty str)  ``""`` (quoted empty)       ``""``
literal ``"null"``  ``"null"`` (quoted)         ``"null"``
string w/ ``,"``\\n  CSV-quoted                  the string
other string        bare                        the string
number / bool       bare token                  ``int``/``float``/``bool``
array / object      bare JSON (``json``)        the value
array of objects    quoted render (``table``)   the array
==================  ==========================  ============================

Resource limits mirror ``verify.rs``: a column name splits on ``.`` into at
most 64 segments, and each present cell is charged its segment characters
plus ``5 * (1 + segment count)`` for the objects ``_assign`` allocates along
it and its value text, against ``64 * len(text)`` output characters. Empty
path segments (older renders such as ``[N]{:int}`` and ``[N]{meta.:int}``)
are read for compatibility and charged the same per-object cost; new tables
never author them.

Compatibility with renders written before this grammar: tables decode as
before; bucket blocks without an ``__order:`` line, and ``json`` cells holding
the old ``{"_compaction": ...}`` nested form, decode to ``None`` (their order or
meaning cannot be established), never to a different value.
"""

from __future__ import annotations

import json
import re
from typing import Any

# Bare cells the native formatter emits for an absent key and for JSON null.
# The strings "" and "null" are always CSV-quoted, so neither is ambiguous.
MISSING_CELL = ""
NULL_TOKEN = "null"

#: Substrings that mark removed or offloaded content (see the grammar).
REMOVAL_MARKERS = ("<<ccr:", "__dropped:", "_ccr_dropped", "Retrieve more: hash=")
#: Object keys serde_json (arbitrary_precision) reads as numbers or raw values;
#: text holding one is rejected so the Rust and Python decoders agree.
SERDE_PRIVATE_PREFIX = "$serde_json::private::"


# Resource bounds, equal to the Rust decoder's (``verify.rs``).
MAX_TEXT_BYTES = 64 << 20
MAX_PATH_SEGMENTS = 64
MAX_TABLE_NESTING = 3
#: serde_json's recursion limit: a deeper ``json`` cell is "not JSON" in both.
MAX_JSON_DEPTH = 127
#: Most decoded output per character of text: each present cell is charged
#: its column path's segments, the objects ``_assign`` allocates along it,
#: plus its value text (the legend string for a legend cell), in characters;
#: decoding stops past this multiple of the text's length.
MAX_EXPANSION = 64
#: JSON punctuation each object ``_assign`` allocates adds to the decoded
#: output (``{"key":`` and its closing ``}``); charged per allocated object.
OBJECT_CHARS = 5
#: Python's smallest allowed int-digit limit; longer number tokens reject.
MAX_NUMBER_LEN = 640

_TYPES = frozenset({"int", "float", "bool", "string", "json", "null", "table"})
_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_DECIMAL = re.compile(r"0|[1-9][0-9]{0,17}")
_BARE_END = re.compile(r"[,\n]")
#: What matters when looking for the bracket that closes a bare JSON cell: a
#: whole JSON string, a bracket, a quote left open, or a line break.
_JSON_CELL_TOKEN = re.compile(r'"(?:[^"\\\n\r]|\\[^\n\r])*"|[\[{\]}"\n\r]')
_SURROGATE = re.compile("[\ud800-\udfff]")
_NOT_JSON = object()


class _Reject(Exception):
    """Internal: the text is not a valid render. Never escapes this module."""


def _peel(text: str) -> str:
    """Strip a JSON-string wrapper around a densified block.

    When ContentRouter densifies a tool result whose content was a JSON array,
    it re-serializes the compacted block as a JSON string, so the stored content
    is ``"[N]{...}\\n..."`` (leading quote, escaped newlines) rather than the
    bare block. A render never starts with ``"``, so peeling is unambiguous;
    the grammar's ``text`` rule allows one such wrapper, in both decoders.
    """
    if text[:1] == '"':
        try:
            inner = json.loads(text)
        except (ValueError, TypeError):
            return text
        if isinstance(inner, str):
            return inner
    return text


def is_compacted(text: str) -> bool:
    """Return True if ``text`` looks like a densified block.

    A cheap structural gate for :func:`expand_compacted`, not a validation:
    the first non-empty line must open with ``[<digits>]{`` or ``[<digits>+]{``
    (and close the brace on that line) or with ``__buckets:``. Accepts a
    JSON-string-wrapped block.
    """
    if not text:
        return False
    first = _peel(text).lstrip().split("\n", 1)[0]
    if first.startswith("__buckets:"):
        return True
    if not first.startswith("["):
        return False
    rbracket = first.find("]")
    count = first[1:rbracket].removesuffix("+")  # `+`: see the grammar
    if rbracket < 2 or not count.isdigit():
        return False
    return first[rbracket + 1 : rbracket + 2] == "{" and "}" in first[rbracket:]


def contains_removal_marker(text: str) -> bool:
    """True if ``text`` carries a removal marker (CCR, dropped rows, ...).

    Any such signal means the text alone cannot reconstruct the original —
    the compression removed content rather than densifying it.
    """
    return any(marker in text for marker in REMOVAL_MARKERS)


def same_json(a: Any, b: Any) -> bool:
    """Exact equality of two ``json.loads`` results.

    Unlike ``==`` it keeps ``True``, ``1`` and ``1.0`` apart, tells ``0.0``
    from ``-0.0``, and compares object keys in order.
    """
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return list(a) == list(b) and all(same_json(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same_json(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return repr(a) == repr(b)
    return bool(a == b)


# ─────────────────────────────── decoder ───────────────────────────────


class _Column:
    __slots__ = ("name", "path", "path_cost", "kind", "bare_json", "legend")

    def __init__(self, name: str, kind: str) -> None:
        self.name = name
        self.path = name.split(".")
        path_chars = sum(len(segment) for segment in self.path)
        # Segment characters plus per-object overhead for the nested
        # objects ``_assign`` allocates (at least one per allocated
        # object, i.e. ``1 + segment count``); mirrors verify.rs.
        self.path_cost = path_chars + OBJECT_CHARS * (1 + len(self.path))
        self.kind = kind
        # A bare cell may hold a whole JSON array or object (``+`` header).
        self.bare_json = False
        self.legend: list[str] | None = None


def _decimal(text: str) -> int:
    if not _DECIMAL.fullmatch(text):
        raise _Reject
    return int(text)


def _line(s: str, i: int) -> tuple[str, int]:
    """The text from ``i`` to the next LF, and the index after that LF."""
    end = s.find("\n", i)
    if end < 0:
        raise _Reject
    return s[i:end], end + 1


def _cell(s: str, i: int) -> tuple[bool, str, int]:
    """One CSV cell at ``s[i:]``: ``(quoted, text, index after it)``."""
    if s.startswith('"', i):
        parts: list[str] = []
        j = i + 1
        while True:
            q = s.find('"', j)
            if q < 0:
                raise _Reject  # unterminated quote
            parts.append(s[j:q])
            if s.startswith('"', q + 1):
                parts.append('"')
                j = q + 2
                continue
            return True, "".join(parts), q + 1
    m = _BARE_END.search(s, i)
    end = m.start() if m else len(s)
    raw = s[i:end]
    if '"' in raw or "\r" in raw:
        raise _Reject
    return False, raw, end


def _json_cell(s: str, i: int) -> tuple[bool, str, int]:
    """The bare JSON array or object at ``s[i:]``, up to the bracket that
    closes it; rejects when a line break or the end comes first."""
    depth = 0
    for m in _JSON_CELL_TOKEN.finditer(s, i):
        token = m.group()
        if token in "[{":
            depth += 1
        elif token in "]}":
            depth -= 1
            if depth == 0:
                return False, s[i : m.end()], m.end()
        elif len(token) == 1:
            break  # a line break or an unterminated string
    raise _Reject


def _no_constant(token: str) -> Any:
    raise ValueError(f"not JSON: {token}")


def _strict_json(text: str) -> Any:
    """``text`` as strict JSON, or ``_NOT_JSON``. Matches serde_json: no
    NaN/Infinity, no lone surrogates, nesting at most ``MAX_JSON_DEPTH``.
    Valid JSON holding a number token over ``MAX_NUMBER_LEN`` (measured as
    serde_json writes it: an unsigned exponent gains a ``+``) rejects the
    whole text, as does an object key starting with ``SERDE_PRIVATE_PREFIX``
    (escaped or not); invalid JSON is just not JSON, whatever it holds."""
    too_long: list[str] = []

    def number(parse: Any) -> Any:
        def hook(token: str) -> Any:
            e = max(token.find("e"), token.find("E"))
            serde_len = len(token) + (e >= 0 and token[e + 1] not in "+-")
            if serde_len > MAX_NUMBER_LEN:
                too_long.append(token)
                return 0  # placeholder: the text is rejected below
            return parse(token)

        return hook

    try:
        # Objects stay as their full member lists until checked: serde_json
        # reads every member, including those a repeated key overwrites.
        tree = json.loads(
            text,
            parse_int=number(int),
            parse_float=number(float),
            parse_constant=_no_constant,
            object_pairs_hook=_Members,
        )
    except (ValueError, RecursionError):
        return _NOT_JSON
    if _has_serde_private_key(tree):
        raise _Reject
    if not _json_fits(tree):
        return _NOT_JSON
    if too_long:
        raise _Reject
    return _collapse(tree)


class _Members(list[tuple[str, Any]]):
    """A parsed JSON object as all its ``(key, value)`` members, repeats
    included."""


def _collapse(tree: Any) -> Any:
    """``tree`` as ``json.loads`` returns it: each object a dict holding
    the last value of a repeated key at its first position."""
    if isinstance(tree, _Members):
        return {k: _collapse(v) for k, v in tree}
    if isinstance(tree, list):
        return [_collapse(v) for v in tree]
    return tree


def _has_serde_private_key(tree: Any) -> bool:
    """Whether an object in ``tree`` has a key serde_json reads as a number
    or raw value; ``json.loads`` has already decoded any escapes in it."""
    stack = [tree]
    while stack:
        v = stack.pop()
        if isinstance(v, _Members):
            if any(k.startswith(SERDE_PRIVATE_PREFIX) for k, _ in v):
                return True
            stack.extend(x for _, x in v)
        elif isinstance(v, list):
            stack.extend(v)
    return False


def _json_fits(tree: Any) -> bool:
    stack: list[tuple[Any, int]] = [(tree, 0)]
    while stack:
        v, depth = stack.pop()
        if isinstance(v, str):
            if _SURROGATE.search(v):
                return False
        elif isinstance(v, list):
            if depth + 1 > MAX_JSON_DEPTH:
                return False
            if isinstance(v, _Members):
                if any(_SURROGATE.search(k) for k, _ in v):
                    return False
                stack.extend((x, depth + 1) for _, x in v)
            else:
                stack.extend((x, depth + 1) for x in v)
    return True


def _assign(record: dict[str, Any], path: list[str], value: Any) -> None:
    cur = record
    for key in path[:-1]:
        nxt = cur.setdefault(key, {})
        if not isinstance(nxt, dict):
            raise _Reject
        cur = nxt
    if path[-1] in cur:
        raise _Reject
    cur[path[-1]] = value


def _parse_header(line: str) -> tuple[list[_Column], int, int]:
    if not line.startswith("[") or "\r" in line:
        raise _Reject
    rb = line.find("]{")
    if rb < 0:
        raise _Reject
    count = line[1:rb]
    marked = count.endswith("+")
    n_rows = _decimal(count[:-1] if marked else count)
    rest = line[rb + 2 :]
    if rest.endswith("}"):
        body, n_legends = rest[:-1], 0
    else:
        body, sep, k = rest.rpartition("} __dict:")
        if not sep:
            raise _Reject
        n_legends = _decimal(k)
        if n_legends == 0:
            raise _Reject
    if not body:
        if n_legends or marked:
            raise _Reject
        return [], n_rows, 0
    cols = []
    for decl in body.split(","):
        name, sep, tag = decl.rpartition(":")
        kind = tag[:-1] if tag.endswith("?") else tag
        if not sep or kind not in _TYPES or name.count(".") >= MAX_PATH_SEGMENTS:
            raise _Reject
        # Empty path segments are legacy-read compatible (older producers
        # emitted ``:int`` / ``meta.:int``); ``path_cost`` still charges
        # every allocated object, empty-segment levels included. New
        # tables never author them (see the Rust compactor).
        cols.append(_Column(name, kind))
    if len({c.name for c in cols}) != len(cols):
        raise _Reject  # a repeated column name
    # `+` marks a `table` column or bare arrays and objects in a `json` one.
    kinds = {c.kind for c in cols}
    if not kinds & {"table", "json"} if marked else "table" in kinds:
        raise _Reject
    for c in cols:
        c.bare_json = marked and c.kind == "json"
    return cols, n_rows, n_legends


def _parse_legend(open_cols: dict[str, _Column], line: str) -> tuple[_Column, list[str]]:
    """``@name=["v0",...]``, split at the first ``=``: ``name`` must be a
    column in ``open_cols`` (string columns without a legend yet) and the
    rest a JSON array of strings. A column whose name holds ``=`` has no
    legend."""
    name, eq, payload = line[1:].partition("=")
    col = open_cols.get(name)
    # No CR: JSON would take a trailing CR as whitespace.
    if not line.startswith("@") or "\r" in line or not eq or col is None:
        raise _Reject
    value = _strict_json(payload)
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise _Reject
    return col, value


class _Decoder:
    def __init__(self, budget: int, cap: int) -> None:
        # Every record takes at least one byte of text.
        self.budget = budget
        # Output charged so far, and its cap (see ``MAX_EXPANSION``).
        self.spent = 0
        self.cap = cap

    def charge(self, n: int) -> None:
        self.spent += n
        if self.spent > self.cap:
            raise _Reject

    def render(self, s: str, i: int, nesting: int) -> tuple[list[dict[str, Any]], int]:
        if s.startswith("__buckets:", i):
            return self.buckets(s, i + len("__buckets:"), nesting)
        return self.table(s, i, nesting)

    def buckets(self, s: str, i: int, nesting: int) -> tuple[list[dict[str, Any]], int]:
        _, _, i = _cell(s, i)
        if not s.startswith("\n__order:", i):
            raise _Reject
        line, i = _line(s, i + len("\n__order:"))
        order: list[int] = []
        for run in line.split(","):
            index, star, repeat = run.partition("*")
            n = _decimal(repeat) if star else 1
            if n == 0 or len(order) + n > self.budget:
                raise _Reject
            order.extend([_decimal(index)] * n)
        # Every bucket holds at least one row, so a larger index is invalid;
        # checked before ``counts`` is sized by it.
        if max(order) >= len(order):
            raise _Reject
        counts = [0] * (max(order) + 1)
        for b in order:
            counts[b] += 1
        if 0 in counts:
            raise _Reject
        tables = []
        for count in counts:
            if not s.startswith("__key:", i):
                raise _Reject
            _, _, i = _cell(s, i + len("__key:"))
            if not s.startswith("\n", i):
                raise _Reject
            rows, i = self.table(s, i + 1, nesting)
            if len(rows) != count:
                raise _Reject
            tables.append(iter(rows))
        return [next(tables[b]) for b in order], i

    def table(self, s: str, i: int, nesting: int) -> tuple[list[dict[str, Any]], int]:
        header, i = _line(s, i)
        cols, n_rows, n_legends = _parse_header(header)
        if n_rows > self.budget:
            raise _Reject
        # Legend targets: string columns by name, each usable once.
        open_cols = {c.name: c for c in cols if c.kind == "string"} if n_legends else {}
        for _ in range(n_legends):
            line, i = _line(s, i)
            col, legend = _parse_legend(open_cols, line)
            del open_cols[col.name]
            col.legend = legend
        rows = []
        for _ in range(n_rows):
            record, i = self.record(s, i, cols, nesting)
            rows.append(record)
        return rows, i

    def record(
        self, s: str, i: int, cols: list[_Column], nesting: int
    ) -> tuple[dict[str, Any], int]:
        record: dict[str, Any] = {}
        cells, i = _raw_record(s, i, cols)
        for (quoted, text), col in zip(cells, cols):
            present, value = self.value(quoted, text, col, nesting)
            if present:
                _assign(record, col.path, value)
        return record, i

    def value(self, quoted: bool, text: str, col: _Column, nesting: int) -> tuple[bool, Any]:
        """``(present, value)``; ``present=False`` is an absent key."""
        if not quoted and text == MISSING_CELL:
            return False, None
        if col.legend is not None and not quoted and text != NULL_TOKEN:
            index = _decimal(text)
            if index >= len(col.legend):
                raise _Reject
            self.charge(col.path_cost + len(col.legend[index]))
            return True, col.legend[index]
        self.charge(col.path_cost + len(text))
        if not quoted and text == NULL_TOKEN:
            return True, None
        if col.legend is not None:
            return True, text
        kind = col.kind
        if kind == "string":
            return True, text
        if kind in ("int", "float") and not quoted:
            if len(text) > MAX_NUMBER_LEN or not _NUMBER.fullmatch(text):
                raise _Reject
            return True, json.loads(text)
        if kind == "bool" and not quoted:
            if text == "true":
                return True, True
            if text == "false":
                return True, False
            raise _Reject
        if kind == "json":
            value = _strict_json(text)
            if value is _NOT_JSON:
                return True, text
            # Older renderers wrote generated nested tables as
            # ``{"_compaction": ...}`` objects in json cells; such an object
            # cannot be told apart from data, so it is not decoded at all.
            if isinstance(value, dict) and "_compaction" in value:
                raise _Reject
            return True, value
        if kind == "table" and quoted:
            if nesting >= MAX_TABLE_NESTING:
                raise _Reject
            rows, end = self.render(text, 0, nesting + 1)
            if end != len(text):
                raise _Reject
            return True, rows
        raise _Reject


def _raw_record(s: str, i: int, cols: list[_Column]) -> tuple[list[tuple[bool, str]], int]:
    """The ``(quoted, text)`` cells of one record at ``s[i:]`` and the index
    after its LF; a record with no columns is a lone LF."""
    if not cols:
        if not s.startswith("\n", i):
            raise _Reject
        return [], i + 1
    cells = []
    for n, col in enumerate(cols, 1):
        bare_json = col.bare_json and s.startswith(("[", "{"), i)
        quoted, text, i = _json_cell(s, i) if bare_json else _cell(s, i)
        cells.append((quoted, text))
        if not s.startswith("\n" if n == len(cols) else ",", i):
            raise _Reject
        i += 1
    return cells, i


def _utf8_size(text: str) -> int | None:
    """``text``'s UTF-8 byte length, or ``None`` when it holds lone
    surrogates (not text a render can hold) or exceeds ``MAX_TEXT_BYTES``."""
    if len(text) > MAX_TEXT_BYTES:  # never fewer bytes than characters
        return None
    try:
        size = len(text.encode("utf-8"))
    except UnicodeEncodeError:
        return None
    return size if size <= MAX_TEXT_BYTES else None


def _decode(text: str) -> list[dict[str, Any]] | None:
    size = _utf8_size(text)
    if size is None or contains_removal_marker(text) or SERDE_PRIVATE_PREFIX in text:
        return None
    try:
        rows, end = _Decoder(size, MAX_EXPANSION * len(text)).render(text, 0, 0)
    except _Reject:
        return None
    return rows if end == len(text) else None


def expand_compacted(text: str) -> list[dict[str, Any]] | None:
    """Reconstruct the original array of objects from densified ``text``.

    Returns exactly the array ``text`` encodes, or ``None`` when ``text`` is
    not a complete, well-formed render, holds a removal marker, or is a
    form whose meaning cannot be established (see the module doc). A
    JSON-string-wrapped render is accepted. Never raises.
    """
    if not isinstance(text, str) or len(text) > MAX_TEXT_BYTES:
        return None
    # Like Rust, a wrapper must itself fit (in bytes), not just its render.
    if text[:1] == '"' and _utf8_size(text) is None:
        return None
    return _decode(_peel(text))


# ─────────────────────────── value factoring ───────────────────────────


def _render_raw(quoted: bool, value: str) -> str:
    """A cell's exact wire text from its parsed ``(quoted, text)``."""
    if quoted:
        return '"' + value.replace('"', '""') + '"'
    return value


def _raw_table(text: str) -> tuple[str, list[_Column], list[list[tuple[bool, str]]]] | None:
    """Header line, columns and raw cells of a legend-free top-level table
    that spans all of ``text``; ``None`` for anything else."""
    try:
        header, i = _line(text, 0)
        cols, n_rows, n_legends = _parse_header(header)
        if n_legends or not cols:
            return None
        rows = []
        for _ in range(n_rows):
            cells, i = _raw_record(text, i, cols)
            rows.append(cells)
    except _Reject:
        return None
    return (header, cols, rows) if i == len(text) else None


def factor_values(text: str) -> str:
    """Dictionary-encode low-cardinality string columns. Lossless and reversible.

    SmartCrusher's CSV elides repeated *keys* (the schema header) but still
    repeats low-cardinality *values* on every row — e.g. a ``search_files``
    result repeats the full file path once per match. This pass replaces such a
    column's cells with integer indices into a ``@col=[...]`` legend, hoisting
    each distinct value out of the row body. A column is encoded only when it
    *strictly* saves bytes (legend + indices < the repeated cells) — no
    cardinality threshold, the byte math decides. :func:`expand_compacted`
    reverses it; the result is kept only if it decodes to exactly what
    ``text`` decodes to. Returns ``text`` unchanged when nothing benefits, the
    input is already factored, or it is not a decodable top-level table.

    Preserves a JSON-string wrapper if present (agent tool results are wrapped).
    """
    wrapped = text[:1] == '"'
    inner = _peel(text)
    before = _decode(inner)
    parsed = _raw_table(inner) if before is not None else None
    if parsed is None:
        return text
    head, cols, rows = parsed

    legends: dict[int, list[str]] = {}  # col index -> distinct values (ordered)
    for j, col in enumerate(cols):
        # A legend line splits at its first `=`, so such a name cannot have one.
        if col.kind != "string" or "=" in col.name:
            continue
        order: list[str] = []
        seen: dict[str, int] = {}
        raw_bytes = 0
        index_bytes = 0
        for cells in rows:
            quoted, value = cells[j]
            if not quoted and value in (NULL_TOKEN, MISSING_CELL):
                continue  # null / missing stay inline
            raw_bytes += len(_render_raw(quoted, value))
            if value not in seen:
                seen[value] = len(order)
                order.append(value)
            index_bytes += len(str(seen[value]))
        if not order:
            continue
        legend_json = json.dumps(order, ensure_ascii=False, separators=(",", ":"))
        legend_bytes = len("@") + len(col.name) + len("=") + len(legend_json) + 1
        if legend_bytes + index_bytes < raw_bytes:
            legends[j] = order

    if not legends:
        return text

    legend_lines = []
    index_maps: dict[int, dict[str, int]] = {}
    for j in sorted(legends):
        index_maps[j] = {v: i for i, v in enumerate(legends[j])}
        legend_json = json.dumps(legends[j], ensure_ascii=False, separators=(",", ":"))
        legend_lines.append(f"@{cols[j].name}={legend_json}")

    out_rows = []
    for cells in rows:
        rendered = []
        for j, (quoted, value) in enumerate(cells):
            inline = not quoted and value in (NULL_TOKEN, MISSING_CELL)
            if j in index_maps and not inline:
                rendered.append(str(index_maps[j][value]))
            else:
                rendered.append(_render_raw(quoted, value))
        out_rows.append(",".join(rendered) + "\n")

    factored = (
        f"{head} __dict:{len(legends)}\n"
        + "".join(line + "\n" for line in legend_lines)
        + "".join(out_rows)
    )
    after = _decode(factored)
    if after is None or not same_json(after, before):
        return text
    return json.dumps(factored, ensure_ascii=False) if wrapped else factored
