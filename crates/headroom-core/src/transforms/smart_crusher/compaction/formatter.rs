//! Formatter trait + the built-in implementations.
//!
//! [`Formatter`] walks a [`Compaction`] tree and renders bytes. It's the
//! pluggable seam where users (or Enterprise plugins) choose how the
//! compacted output looks.
//!
//! # Built-ins
//!
//! - [`JsonFormatter`] — single-line / pretty JSON. Easy to parse,
//!   wider model familiarity, larger byte size. Default for the
//!   debugging path.
//! - [`CsvSchemaFormatter`] — `[N]{cols}` row-count-and-shape
//!   declaration + typed column header + CSV-escaped rows. Steals
//!   TOON's most useful idea (the `[N]{cols}` declaration) without
//!   adopting TOON's bespoke escaping rules — every model has seen
//!   millions of CSV examples in training.
//! - [`MarkdownKvFormatter`] — the same `[N]{cols}` declaration +
//!   one Markdown list item per row with `key: value` lines.
//!   Token-heavier than CSV (field names repeat per row) but
//!   format-comprehension benchmarks favor KV for read-back accuracy.
//!
//! # Nested cells
//!
//! The formatters handle [`CellValue::Nested`] by recursively
//! formatting the sub-compaction and embedding the result. The CSV
//! formatter wraps nested output in CSV-quoted form; the JSON
//! formatter embeds it as a structured JSON object.
//!
//! # Opaque cells
//!
//! [`CellValue::OpaqueRef`] renders as a structured marker the model
//! can recognize: `<<ccr:HASH,KIND,SIZE>>`. This format is fixed across
//! all built-in formatters so downstream consumers can pattern-match
//! markers regardless of which formatter produced them.
//!
//! # csv-schema wire grammar
//!
//! [`CsvSchemaFormatter`] writes, and `verify::decode` (Rust) and
//! `headroom.transforms.compaction_codec.expand_compacted` (Python) read,
//! exactly this grammar. Both decoders are total: they return the array
//! the text encodes, or nothing; never a partial or guessed value.
//!
//! ```text
//! text     = render / json-string     ; a JSON string whose value is a render
//! render   = table / buckets
//! table    = header LF legend{K} record{N}
//! header   = "[" N ["+"] "]{" [column *("," column)] "}" [" __dict:" K]
//! column   = name ":" type ["?"]                 ; split at the LAST ':'
//! type     = "int" / "float" / "bool" / "string" / "json" / "null" / "table"
//! legend   = "@" name "=" json-array-of-strings LF   ; split at the FIRST '='
//!                                     ; header and legend lines hold no CR
//! record   = LF                                  ; a table with no columns
//!          / cell *("," cell) LF                 ; one cell per column
//! cell     = quoted / bare
//! quoted   = DQUOTE *(any-but-DQUOTE / DQUOTE DQUOTE) DQUOTE
//! bare     = *(any but "," DQUOTE CR LF)
//!          / json-array / json-object         ; `json` column, "+" header
//! buckets  = "__buckets:" cell LF "__order:" run *("," run) LF bucket{B}
//! run      = index ["*" count]
//! bucket   = "__key:" cell LF table
//! N, K, index, count = "0" / %x31-39 *DIGIT       ; K, count >= 1
//! ```
//!
//! - **Text.** A render starts at its first byte and ends with the LF of
//!   its last record: no leading or trailing text, no CR outside quotes.
//!   Quoted cells keep CR, LF and CRLF verbatim. At most 64 MiB, and at
//!   most 64 characters of output per character of text: each present
//!   cell costs its column path's segment characters, `5 × (1 + segment
//!   count)` for the objects `assign` allocates along it, plus its value
//!   text (the legend string for a legend cell).
//! - **Removal.** A text containing `<<ccr:`, `__dropped:`,
//!   `_ccr_dropped` or `Retrieve more: hash=` *anywhere* (quoted or not)
//!   is not reversible from the text and decodes to nothing. The opt-in
//!   drop summaries write `__dropped:k` after a header. So does a text
//!   containing `$serde_json::private::`, or a `json` cell with an object
//!   key that starts with it once decoded (`\u0024serde_json::...`):
//!   serde_json (with `arbitrary_precision`) reads such object keys as
//!   numbers or raw values, so the two decoders could not agree; producers
//!   leave input containing it uncompacted.
//! - **Names.** A column name is split on `.` into a path of at most 64
//!   segments and its cells are assigned along it, creating objects. An
//!   empty segment (including an empty column name) is read for
//!   compatibility with older producers (e.g. `[N]{:int}`,
//!   `[N]{meta.:int}`) and charged like every allocated path object; new
//!   tables never author empty segments (the compactor declines them).
//!   Assigning over an existing key, or through a non-object, rejects the
//!   text. Keys appear in the decoded object in column order.
//! - **Cells.** In every column a bare empty cell is an absent key and a
//!   bare `null` is JSON null. Otherwise, by column type:
//!   `string`: the cell text, bare or quoted.
//!   `int`/`float`: a bare RFC 8259 number token of at most 640 bytes.
//!   Its digits are kept as written (`1.0`, `1e3`, `-0` stay distinct from
//!   `1`, `1000`, `0`); only the exponent's spelling is normalised, as
//!   serde_json writes it (`1E3`, `1e3`, `1E+3` all read as `1e+3`).
//!   A number inside a `json` cell is held to the same 640 bytes, measured
//!   in that written form.
//!   `bool`: bare `true` / `false`. `null`: nothing else.
//!   `json`: under a `+` header, a bare cell that starts with `[` or `{`
//!   runs to the bracket that closes it (brackets inside JSON strings do
//!   not count), on the same line; without one the text is rejected. Any
//!   other bare cell ends at `,` or LF. The cell text (bare or quoted) is parsed as strict JSON (no
//!   `NaN`/`Infinity`, no lone surrogates, nesting at most 127, numbers at
//!   most 640 bytes); text that does not parse is that string. A parsed
//!   object with a `_compaction` key rejects the text: older renderers
//!   wrote generated nested tables that way, so it cannot be told from
//!   data. The writer JSON-quotes any string that would parse.
//!   `table`: a quoted cell holding a whole nested render (at most three
//!   levels deep), which decodes to the array it encodes. A header has
//!   `+` after its row count when it declares a `table` column, or a `json`
//!   column with an array or object written bare:
//!   decoders released before `table` columns read an unknown type as a
//!   string, and the `+` makes them reject the text instead.
//!   A column with a legend: a bare decimal index into the legend, or a
//!   quoted literal string. A legend names a `string` column without one
//!   yet; a column whose name holds `=` cannot have a legend.
//! - **Buckets.** `__order:` lists, for each row in input order, the index
//!   of the bucket it was written to (run-length: `0*3,1,0` is 0,0,0,1,0).
//!   There are as many buckets as 1 + the largest index; each is used,
//!   and bucket b's table holds exactly as many records as b appears.
//!   The `__buckets:` and `__key:` cells are labels for the reader. A
//!   bucket block without an `__order:` line was written before order was
//!   recorded and decodes to nothing.
//! - **Exactness.** Decoding yields the input value with its JSON types,
//!   object key order and number tokens (up to exponent spelling, above).
//!   Python, which has no lexical
//!   numbers, yields what `json.loads` of the input yields.
//!
//! Every producer of csv-schema text (`SmartCrusher::crush_array`, the
//! `DocumentCompactor` walker, Python's `factor_values`) decodes what it
//! wrote and keeps it only if it gets the input back.

use serde_json::{json, Value};

use super::ir::{CellValue, Compaction, OpaqueKind, Row, Schema};

/// Format a `Compaction` tree into bytes.
pub trait Formatter: Send + Sync {
    /// Stable name for telemetry (e.g. `"json"`, `"csv-schema"`).
    fn name(&self) -> &str;

    /// Render the compaction. Implementations should be deterministic
    /// for stable test parity.
    fn format(&self, c: &Compaction) -> String;

    /// Cheap byte-size estimate. Default impl renders and measures.
    /// Override for cases where rendering is expensive.
    fn estimate_bytes(&self, c: &Compaction) -> usize {
        self.format(c).len()
    }
}

// ─────────────────────────── JSON formatter ───────────────────────────

/// Renders a `Compaction` as structured JSON. Single-line by default
/// for token-tight output; set `pretty = true` for human inspection.
#[derive(Debug, Clone, Default)]
pub struct JsonFormatter {
    pub pretty: bool,
}

impl JsonFormatter {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn pretty(mut self) -> Self {
        self.pretty = true;
        self
    }
}

impl Formatter for JsonFormatter {
    fn name(&self) -> &str {
        "json"
    }

    fn format(&self, c: &Compaction) -> String {
        let v = compaction_to_json(c);
        if self.pretty {
            serde_json::to_string_pretty(&v).unwrap_or_default()
        } else {
            serde_json::to_string(&v).unwrap_or_default()
        }
    }
}

fn compaction_to_json(c: &Compaction) -> Value {
    match c {
        Compaction::Table {
            schema,
            rows,
            original_count,
        } => json!({
            "_compaction": "table",
            "_schema": schema_to_json(schema),
            "_kept": rows.len(),
            "_total": original_count,
            "_rows": rows
                .iter()
                .map(|row| row_to_json(row, schema.fields.len()))
                .collect::<Vec<_>>(),
        }),
        Compaction::Buckets {
            discriminator,
            buckets,
            original_count,
            ..
        } => json!({
            "_compaction": "buckets",
            "_discriminator": discriminator,
            "_total": original_count,
            "_buckets": buckets
                .iter()
                .map(|b| json!({
                    "_key": b.key.clone(),
                    "_schema": schema_to_json(&b.schema),
                    "_rows": b
                        .rows
                        .iter()
                        .map(|row| row_to_json(row, b.schema.fields.len()))
                        .collect::<Vec<_>>(),
                }))
                .collect::<Vec<_>>(),
        }),
        Compaction::OpaqueRef {
            ccr_hash,
            byte_size,
            kind,
        } => json!({
            "_compaction": "ccr",
            "_hash": ccr_hash,
            "_size": byte_size,
            "_kind": opaque_kind_str(kind),
        }),
        Compaction::Untouched(v) => v.clone(),
    }
}

fn schema_to_json(s: &Schema) -> Value {
    Value::Array(
        s.fields
            .iter()
            .map(|f| {
                let mut obj = serde_json::Map::new();
                obj.insert("name".into(), Value::String(f.name.clone()));
                obj.insert("type".into(), Value::String(f.type_tag.clone()));
                if f.nullable {
                    obj.insert("nullable".into(), Value::Bool(true));
                }
                Value::Object(obj)
            })
            .collect(),
    )
}

fn row_to_json(row: &Row, columns: usize) -> Value {
    debug_assert_row_shape(row, columns);
    // JSON rows stay positional: absent columns render as null, matching
    // `CellValue::Missing`.
    let mut cells = vec![Value::Null; columns];
    for (col, cell) in &row.0 {
        if let Some(slot) = cells.get_mut(*col) {
            *slot = cell_to_json(cell);
        }
    }
    Value::Array(cells)
}

/// Debug check for [`Row`]'s sparse invariant: sorted, unique, in-range
/// columns with no `Missing` entries. Release builds trust the compactor
/// and ignore malformed extras deterministically.
fn debug_assert_row_shape(row: &Row, columns: usize) {
    debug_assert!(
        row.0.windows(2).all(|w| w[0].0 < w[1].0)
            && row
                .0
                .iter()
                .all(|(col, cell)| *col < columns && !matches!(cell, CellValue::Missing)),
        "row must hold sorted, unique, in-range, non-Missing cells: {row:?}"
    );
}

fn cell_to_json(c: &CellValue) -> Value {
    match c {
        CellValue::Scalar(v) => v.clone(),
        CellValue::Missing => Value::Null,
        CellValue::Nested(sub) => compaction_to_json(sub),
        CellValue::OpaqueRef {
            ccr_hash,
            byte_size,
            kind,
        } => json!({
            "_ccr": ccr_hash,
            "_size": byte_size,
            "_kind": opaque_kind_str(kind),
        }),
    }
}

fn opaque_kind_str(k: &OpaqueKind) -> String {
    match k {
        OpaqueKind::Base64Blob => "base64".into(),
        OpaqueKind::LongString => "string".into(),
        OpaqueKind::HtmlChunk => "html".into(),
        OpaqueKind::Other(s) => s.clone(),
    }
}

// ─────────────────────────── CSV+schema formatter ───────────────────────────

/// Renders a `Compaction` as `[N]{col1:type1,col2:type2}` declaration +
/// CSV-escaped rows. Nested cells render as JSON inline; opaque cells
/// render as `<<ccr:...>>` markers.
#[derive(Debug, Clone, Default)]
pub struct CsvSchemaFormatter {
    /// If true, emit a `__total:N` line when rows were dropped under
    /// budget. Costs a few bytes; useful for downstream telemetry.
    pub include_drop_summary: bool,
}

impl CsvSchemaFormatter {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_drop_summary(mut self) -> Self {
        self.include_drop_summary = true;
        self
    }
}

impl Formatter for CsvSchemaFormatter {
    fn name(&self) -> &str {
        "csv-schema"
    }

    fn format(&self, c: &Compaction) -> String {
        let mut out = String::new();
        write_compaction(&mut out, c, self);
        out
    }
}

fn write_compaction(out: &mut String, c: &Compaction, fmt: &CsvSchemaFormatter) {
    match c {
        Compaction::Table {
            schema,
            rows,
            original_count,
        } => {
            write_table(out, schema, rows, *original_count, fmt);
        }
        Compaction::Buckets {
            discriminator,
            buckets,
            original_count,
            order,
        } => {
            out.push_str("__buckets:");
            out.push_str(&json_scalar_to_csv(&Value::String(discriminator.clone())));
            if fmt.include_drop_summary {
                let kept: usize = buckets.iter().map(|b| b.rows.len()).sum();
                if kept < *original_count {
                    out.push_str(&format!(" __dropped:{}", original_count - kept));
                }
            }
            out.push_str("\n__order:");
            out.push_str(&order_runs(order));
            out.push('\n');
            for b in buckets {
                out.push_str(&format!("__key:{}\n", json_scalar_to_csv(&b.key)));
                write_table(out, &b.schema, &b.rows, b.rows.len(), fmt);
            }
        }
        Compaction::OpaqueRef {
            ccr_hash,
            byte_size,
            kind,
        } => {
            out.push_str(&format_ccr_marker(ccr_hash, *byte_size, kind));
        }
        Compaction::Untouched(v) => {
            out.push_str(&serde_json::to_string(v).unwrap_or_default());
        }
    }
}

fn write_table(
    out: &mut String,
    schema: &Schema,
    rows: &[Row],
    original_count: usize,
    fmt: &CsvSchemaFormatter,
) {
    // Declaration line: [N]{col:type,col:type,...}, or [N+]{...} when a
    // column is a `table` or a cell is a bare array or object (see the
    // module doc).
    out.push('[');
    out.push_str(&rows.len().to_string());
    let bare_json = |(_, cell): &(usize, CellValue)| {
        matches!(cell, CellValue::Scalar(Value::Array(_) | Value::Object(_)))
    };
    if schema.fields.iter().any(|f| f.type_tag == "table")
        || rows.iter().any(|row| row.0.iter().any(bare_json))
    {
        out.push('+');
    }
    out.push_str("]{");
    let col_decl: Vec<String> = schema
        .fields
        .iter()
        .map(|f| {
            if f.nullable {
                format!("{}:{}?", f.name, f.type_tag)
            } else {
                format!("{}:{}", f.name, f.type_tag)
            }
        })
        .collect();
    out.push_str(&col_decl.join(","));
    out.push('}');
    if fmt.include_drop_summary && rows.len() < original_count {
        out.push_str(&format!(" __dropped:{}", original_count - rows.len()));
    }
    out.push('\n');

    // Cells of a `json` column are decoded with `json.loads`, so a string
    // that looks like a JSON literal needs its own quoting there.
    let json_cols: Vec<bool> = schema.fields.iter().map(|f| f.type_tag == "json").collect();

    // Rows.
    for row in rows {
        debug_assert_row_shape(row, schema.fields.len());
        let mut next = 0usize;
        for col in 0..schema.fields.len() {
            if col > 0 {
                out.push(',');
            }
            let cell = match row.0.get(next) {
                Some((c, cell)) if *c == col => {
                    next += 1;
                    cell
                }
                _ => &CellValue::Missing,
            };
            out.push_str(&format_cell(
                cell,
                json_cols.get(col).copied().unwrap_or(false),
                fmt,
            ));
        }
        out.push('\n');
    }
}

fn format_cell(c: &CellValue, json_col: bool, fmt: &CsvSchemaFormatter) -> String {
    match c {
        CellValue::Missing => String::new(),
        CellValue::Scalar(Value::String(s)) if json_col && is_ambiguous_json_text(s) => {
            // Render as a JSON string literal (then CSV-quoted) so the
            // decoder gets this string back, not the value it spells.
            csv_quote(&serde_json::to_string(s).unwrap_or_default())
        }
        CellValue::Scalar(v) => json_scalar_to_csv(v),
        // A `table` column's cell: the sub-compaction's own render,
        // CSV-quoted. The column type, not the cell text, says so.
        CellValue::Nested(sub) => csv_quote(&fmt.format(sub)),
        CellValue::OpaqueRef {
            ccr_hash,
            byte_size,
            kind,
        } => format_ccr_marker(ccr_hash, *byte_size, kind),
    }
}

/// Run-length `__order:` body: `0*3,1,0` for buckets 0,0,0,1,0.
fn order_runs(order: &[usize]) -> String {
    let mut runs: Vec<String> = Vec::new();
    let mut i = 0;
    while i < order.len() {
        let b = order[i];
        let n = order[i..].iter().take_while(|&&x| x == b).count();
        runs.push(if n == 1 {
            b.to_string()
        } else {
            format!("{b}*{n}")
        });
        i += n;
    }
    runs.join(",")
}

fn format_ccr_marker(hash: &str, byte_size: usize, kind: &OpaqueKind) -> String {
    let kind_str = match kind {
        OpaqueKind::Base64Blob => "base64",
        OpaqueKind::LongString => "string",
        OpaqueKind::HtmlChunk => "html",
        OpaqueKind::Other(s) => s.as_str(),
    };
    format!(
        "<<ccr:{},{},{}>>",
        hash,
        kind_str,
        humanize_bytes(byte_size)
    )
}

fn humanize_bytes(n: usize) -> String {
    if n < 1024 {
        return format!("{n}B");
    }
    let kb = n as f64 / 1024.0;
    if kb < 1024.0 {
        return format!("{kb:.1}KB");
    }
    let mb = kb / 1024.0;
    format!("{mb:.1}MB")
}

fn json_scalar_to_csv(v: &Value) -> String {
    match v {
        // Keep null distinct from CellValue::Missing (empty field) and
        // Value::String("") (quoted empty field). Literal string "null"
        // is quoted below so these cases remain byte-distinguishable.
        Value::Null => "null".to_string(),
        Value::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => {
            if s.is_empty() || s == "null" || needs_csv_quote(s) {
                csv_quote(s)
            } else {
                s.clone()
            }
        }
        // Compact JSON shows where it ends and holds no raw line break, so
        // it needs no CSV quoting, which would double every quote in it.
        _ => serde_json::to_string(v).unwrap_or_default(),
    }
}

/// True when `json.loads` could parse `s` into something other than the
/// string itself. A conservative superset: after trimming JSON white
/// space, `s` starts with `[`, `{`, `"`, `-` or a digit, or is one of the
/// bare literals Python accepts (`true`, `false`, `null`, `NaN`,
/// `Infinity`).
fn is_ambiguous_json_text(s: &str) -> bool {
    let t = s.trim_matches(|c| matches!(c, ' ' | '\t' | '\n' | '\r'));
    matches!(t.chars().next(), Some('[' | '{' | '"' | '-' | '0'..='9'))
        || matches!(t, "true" | "false" | "null" | "NaN" | "Infinity")
}

fn needs_csv_quote(s: &str) -> bool {
    s.contains(',') || s.contains('"') || s.contains('\n') || s.contains('\r')
}

fn csv_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        if c == '"' {
            out.push('"');
            out.push('"');
        } else {
            out.push(c);
        }
    }
    out.push('"');
    out
}

// ─────────────────────────── Markdown-KV formatter ───────────────────────────

/// Renders a `Compaction` as a `[N]{cols}` declaration followed by one
/// Markdown list item per row, each cell on its own `key: value` line.
///
/// Token-heavier than [`CsvSchemaFormatter`] (field names repeat per
/// row), but format-comprehension benchmarks show models retrieve
/// values from Markdown-KV substantially more reliably than from CSV.
/// Offered as an opt-in trade of tokens for read accuracy.
///
/// Rendering rules:
/// - Missing cells are omitted entirely (no `key:` line) — sparse rows
///   cost nothing, unlike CSV's positional empty cells.
/// - Strings that would be ambiguous on a line (contain newlines,
///   leading/trailing whitespace, or are empty) render JSON-quoted;
///   everything else renders raw.
/// - Nested cells render as compact inline JSON, matching
///   [`CsvSchemaFormatter`].
/// - Opaque cells keep the fixed `<<ccr:HASH,KIND,SIZE>>` marker
///   contract shared by all formatters.
#[derive(Debug, Clone, Default)]
pub struct MarkdownKvFormatter {
    /// If true, emit a `__dropped:N` note on the declaration line when
    /// rows were dropped under budget. Mirrors
    /// [`CsvSchemaFormatter::include_drop_summary`].
    pub include_drop_summary: bool,
}

impl MarkdownKvFormatter {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_drop_summary(mut self) -> Self {
        self.include_drop_summary = true;
        self
    }
}

impl Formatter for MarkdownKvFormatter {
    fn name(&self) -> &str {
        "markdown-kv"
    }

    fn format(&self, c: &Compaction) -> String {
        let mut out = String::new();
        write_compaction_kv(&mut out, c, self);
        out
    }
}

fn write_compaction_kv(out: &mut String, c: &Compaction, fmt: &MarkdownKvFormatter) {
    match c {
        Compaction::Table {
            schema,
            rows,
            original_count,
        } => {
            write_kv_table(out, schema, rows, *original_count, fmt);
        }
        Compaction::Buckets {
            discriminator,
            buckets,
            original_count,
            ..
        } => {
            out.push_str("__buckets:");
            out.push_str(discriminator);
            if fmt.include_drop_summary {
                let kept: usize = buckets.iter().map(|b| b.rows.len()).sum();
                if kept < *original_count {
                    out.push_str(&format!(" __dropped:{}", original_count - kept));
                }
            }
            out.push('\n');
            for b in buckets {
                out.push_str(&format!("__key:{}\n", kv_scalar(&b.key)));
                write_kv_table(out, &b.schema, &b.rows, b.rows.len(), fmt);
            }
        }
        Compaction::OpaqueRef {
            ccr_hash,
            byte_size,
            kind,
        } => {
            out.push_str(&format_ccr_marker(ccr_hash, *byte_size, kind));
        }
        Compaction::Untouched(v) => {
            out.push_str(&serde_json::to_string(v).unwrap_or_default());
        }
    }
}

fn write_kv_table(
    out: &mut String,
    schema: &Schema,
    rows: &[Row],
    original_count: usize,
    fmt: &MarkdownKvFormatter,
) {
    // Same declaration line as the CSV formatter: keeps row count and
    // typed shape up front where the model (and telemetry) expect it.
    // Unlike CSV (pre-existing exposure, kept byte-identical), KV quotes
    // pathological field names here so the declaration parses the same
    // way as the row lines below.
    out.push('[');
    out.push_str(&rows.len().to_string());
    out.push_str("]{");
    let col_decl: Vec<String> = schema
        .fields
        .iter()
        .map(|f| {
            let name = kv_field_name(&f.name);
            if f.nullable {
                format!("{}:{}?", name, f.type_tag)
            } else {
                format!("{}:{}", name, f.type_tag)
            }
        })
        .collect();
    out.push_str(&col_decl.join(","));
    out.push('}');
    if fmt.include_drop_summary && rows.len() < original_count {
        out.push_str(&format!(" __dropped:{}", original_count - rows.len()));
    }
    out.push('\n');

    for row in rows {
        debug_assert_row_shape(row, schema.fields.len());
        let mut wrote_first = false;
        for (col, cell) in &row.0 {
            let Some(field) = schema.fields.get(*col) else {
                continue;
            };
            let rendered = match cell {
                CellValue::Missing => continue,
                CellValue::Scalar(v) => kv_scalar(v),
                CellValue::Nested(sub) => JsonFormatter::new().format(sub),
                CellValue::OpaqueRef {
                    ccr_hash,
                    byte_size,
                    kind,
                } => format_ccr_marker(ccr_hash, *byte_size, kind),
            };
            out.push_str(if wrote_first { "  " } else { "- " });
            out.push_str(&kv_field_name(&field.name));
            out.push_str(": ");
            out.push_str(&rendered);
            out.push('\n');
            wrote_first = true;
        }
        // All-missing row: keep a bare list item so the rendered row
        // count still matches the declaration.
        if !wrote_first {
            out.push_str("-\n");
        }
    }
}

fn kv_scalar(v: &Value) -> String {
    match v {
        Value::Null => "null".to_string(),
        Value::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => {
            if needs_kv_quote(s) {
                serde_json::to_string(s).unwrap_or_default()
            } else {
                s.clone()
            }
        }
        // Object/array fall back to compact JSON (rare — usually
        // already promoted to Nested by the compactor).
        _ => serde_json::to_string(v).unwrap_or_default(),
    }
}

fn needs_kv_quote(s: &str) -> bool {
    s.is_empty()
        || s.contains('\n')
        || s.contains('\r')
        || s.starts_with(char::is_whitespace)
        || s.ends_with(char::is_whitespace)
}

/// Field names are normally bare identifiers, but nothing upstream
/// enforces that. Quote the pathological ones the same way as values:
/// an embedded newline would inject fake row lines, and `": "` inside
/// a key would split the line at the wrong colon on read-back.
fn kv_field_name(name: &str) -> String {
    if needs_kv_quote(name) || name.contains(": ") {
        serde_json::to_string(name).unwrap_or_default()
    } else {
        name.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transforms::smart_crusher::compaction::compactor::compact;
    use crate::transforms::smart_crusher::compaction::compactor::CompactConfig;
    use serde_json::json;

    fn cfg() -> CompactConfig {
        CompactConfig::default()
    }

    // ── JsonFormatter ──

    #[test]
    fn json_formatter_renders_table() {
        let items = vec![
            json!({"id": 1, "name": "alice"}),
            json!({"id": 2, "name": "bob"}),
        ];
        let c = compact(&items, &cfg());
        let out = JsonFormatter::new().format(&c);
        assert!(out.contains("\"_compaction\":\"table\""), "got: {out}");
        assert!(out.contains("\"_kept\":2"));
        assert!(out.contains("alice"));
    }

    #[test]
    fn json_formatter_renders_untouched_verbatim() {
        let c = Compaction::Untouched(json!({"a": 1, "b": [2, 3]}));
        let out = JsonFormatter::new().format(&c);
        assert_eq!(out, r#"{"a":1,"b":[2,3]}"#);
    }

    #[test]
    fn json_formatter_renders_opaque_ref_marker() {
        let mut row = Row::new(vec![CellValue::OpaqueRef {
            ccr_hash: "abc123def456".into(),
            byte_size: 2048,
            kind: OpaqueKind::Base64Blob,
        }]);
        let c = Compaction::Table {
            schema: Schema {
                fields: vec![super::super::ir::FieldSpec {
                    name: "blob".into(),
                    type_tag: "ccr".into(),
                    nullable: false,
                }],
            },
            rows: vec![std::mem::replace(&mut row, Row::new(vec![]))],
            original_count: 1,
        };
        let out = JsonFormatter::new().format(&c);
        assert!(out.contains("\"_ccr\":\"abc123def456\""));
        assert!(out.contains("base64"));
    }

    // ── CsvSchemaFormatter ──

    #[test]
    fn csv_formatter_pure_tabular() {
        let items = vec![
            json!({"id": 1, "name": "alice", "status": "ok"}),
            json!({"id": 2, "name": "bob", "status": "ok"}),
            json!({"id": 3, "name": "carol", "status": "fail"}),
        ];
        let c = compact(&items, &cfg());
        let out = CsvSchemaFormatter::new().format(&c);
        let lines: Vec<&str> = out.trim_end().lines().collect();
        // First line: declaration with [3]{...}
        assert!(lines[0].starts_with("[3]{"), "got line[0]: {}", lines[0]);
        assert!(lines[0].contains("id:int"));
        assert!(lines[0].contains("name:string"));
        assert!(lines[0].contains("status:string"));
        assert_eq!(lines.len(), 4);
    }

    #[test]
    fn csv_formatter_quotes_strings_with_commas() {
        let items = vec![
            json!({"id": 1, "name": "alice, the great"}),
            json!({"id": 2, "name": "bob"}),
        ];
        let c = compact(&items, &cfg());
        let out = CsvSchemaFormatter::new().format(&c);
        assert!(out.contains(r#""alice, the great""#));
    }

    #[test]
    fn csv_formatter_escapes_internal_quotes() {
        let items = vec![
            json!({"id": 1, "msg": "she said \"hi\""}),
            json!({"id": 2, "msg": "ok"}),
        ];
        let c = compact(&items, &cfg());
        let out = CsvSchemaFormatter::new().format(&c);
        assert!(out.contains(r#""she said ""hi""""#));
    }

    #[test]
    fn csv_formatter_renders_buckets() {
        let items = vec![
            json!({"type": "user", "id": 1, "name": "alice"}),
            json!({"type": "user", "id": 2, "name": "bob"}),
            json!({"type": "order", "id": 99, "total": 50}),
            json!({"type": "order", "id": 100, "total": 75}),
        ];
        let c = compact(&items, &cfg());
        let out = CsvSchemaFormatter::new().format(&c);
        assert!(out.starts_with("__buckets:type"));
        assert!(out.contains("__key:order"));
        assert!(out.contains("__key:user"));
    }

    #[test]
    fn csv_formatter_emits_ccr_marker() {
        let big = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=".repeat(8);
        let items = vec![
            json!({"id": 1, "blob": big.clone()}),
            json!({"id": 2, "blob": big.clone()}),
        ];
        let c = compact(&items, &cfg());
        let out = CsvSchemaFormatter::new().format(&c);
        assert!(out.contains("<<ccr:"), "got: {out}");
        assert!(out.contains(",base64,"));
    }

    #[test]
    fn csv_formatter_nested_cell_is_a_quoted_render_in_a_table_column() {
        let items = vec![
            json!({"event": "batch", "payload": [{"x": 1}, {"x": 2}, {"x": 3}]}),
            json!({"event": "batch", "payload": [{"x": 4}, {"x": 5}]}),
        ];
        let c = compact(&items, &cfg());
        let out = CsvSchemaFormatter::new().format(&c);
        assert_eq!(
            out,
            "[2+]{event:string,payload:table}\n\
             batch,\"[3]{x:int}\n1\n2\n3\n\"\n\
             batch,\"[2]{x:int}\n4\n5\n\"\n"
        );
    }

    #[test]
    fn csv_formatter_writes_the_bucket_order() {
        assert_eq!(order_runs(&[0, 0, 0, 1, 0]), "0*3,1,0");
        assert_eq!(order_runs(&[2]), "2");
        assert_eq!(order_runs(&[]), "");
    }

    #[test]
    fn csv_formatter_drop_summary_opt_in() {
        let mut rows = vec![Row::new(vec![CellValue::Scalar(json!(1))])];
        rows.push(Row::new(vec![CellValue::Scalar(json!(2))]));
        let c = Compaction::Table {
            schema: Schema {
                fields: vec![super::super::ir::FieldSpec {
                    name: "x".into(),
                    type_tag: "int".into(),
                    nullable: false,
                }],
            },
            rows,
            original_count: 5, // 3 dropped
        };
        let with_summary = CsvSchemaFormatter::new().with_drop_summary().format(&c);
        assert!(with_summary.contains("__dropped:3"));
        let without = CsvSchemaFormatter::new().format(&c);
        assert!(!without.contains("__dropped"));
    }

    #[test]
    fn csv_formatter_distinguishes_missing_null_empty_and_literal_null() {
        let c = Compaction::Table {
            schema: Schema {
                fields: vec![super::super::ir::FieldSpec {
                    name: "label".into(),
                    type_tag: "string".into(),
                    nullable: true,
                }],
            },
            rows: vec![
                Row::new(vec![CellValue::Missing]),
                Row::new(vec![CellValue::Scalar(Value::Null)]),
                Row::new(vec![CellValue::Scalar(Value::String(String::new()))]),
                Row::new(vec![CellValue::Scalar(Value::String("null".into()))]),
            ],
            original_count: 4,
        };
        let out = CsvSchemaFormatter::new().format(&c);
        assert_eq!(out, "[4]{label:string?}\n\nnull\n\"\"\n\"null\"\n");
    }

    #[test]
    fn csv_formatter_nullable_swap_is_not_identical() {
        let a = vec![
            json!({"id": 1, "label": ""}),
            json!({"id": 2, "label": null}),
        ];
        let b = vec![
            json!({"id": 1, "label": null}),
            json!({"id": 2, "label": ""}),
        ];
        let fa = CsvSchemaFormatter::new().format(&compact(&a, &cfg()));
        let fb = CsvSchemaFormatter::new().format(&compact(&b, &cfg()));
        assert_ne!(fa, fb);
    }

    /// Wire text of the single data row of a one-column table.
    fn one_cell_wire(type_tag: &str, cell: Value) -> String {
        let c = Compaction::Table {
            schema: Schema {
                fields: vec![super::super::ir::FieldSpec {
                    name: "v".into(),
                    type_tag: type_tag.into(),
                    nullable: false,
                }],
            },
            rows: vec![Row::new(vec![CellValue::Scalar(cell)])],
            original_count: 1,
        };
        let out = CsvSchemaFormatter::new().format(&c);
        out.lines().nth(1).unwrap().to_string()
    }

    #[test]
    fn csv_formatter_json_column_quotes_strings_that_parse_as_json() {
        // The cells are built by hand to pin the formatter's contract. Through
        // `compact`, a string that parses as a JSON array or object (`[1]`,
        // `{"a":1}`) never reaches the formatter as a string: the classifier
        // un-escapes it first (`CellClass::StringifiedJson`).
        // (string value, the JSON string literal it is rendered as)
        let cases = [
            ("null", r#""null""#),
            ("true", r#""true""#),
            ("false", r#""false""#),
            ("1", r#""1""#),
            ("-1", r#""-1""#),
            ("1.5", r#""1.5""#),
            ("NaN", r#""NaN""#),
            ("Infinity", r#""Infinity""#),
            ("-Infinity", r#""-Infinity""#),
            (" 2 ", r#"" 2 ""#),
            ("[1]", r#""[1]""#),
            (r#"{"a":1}"#, r#""{\"a\":1}""#),
            (r#""q""#, r#""\"q\"""#),
        ];
        for (s, literal) in cases {
            let wire = one_cell_wire("json", Value::String(s.into()));
            assert_eq!(wire, csv_quote(literal), "json column, string {s:?}");
            // The control: other column types keep the old rendering.
            let control = one_cell_wire("string", Value::String(s.into()));
            assert_eq!(
                control,
                json_scalar_to_csv(&Value::String(s.into())),
                "string column, string {s:?}"
            );
        }
        assert_eq!(
            one_cell_wire("json", Value::String("null".into())),
            r#""""null""""#
        );
        assert_eq!(
            one_cell_wire("string", Value::String("null".into())),
            r#""null""#
        );
        assert_eq!(
            one_cell_wire("string", Value::String("true".into())),
            "true"
        );
    }

    #[test]
    fn csv_formatter_json_column_leaves_other_strings_alone() {
        let cases = [
            ("hello", "hello"),
            ("a,b", r#""a,b""#),
            (r#"q"uote"#, r#""q""uote""#),
            (" ", " "),
            ("x-y", "x-y"),
            ("", r#""""#),
        ];
        for (s, wire) in cases {
            assert_eq!(
                one_cell_wire("json", Value::String(s.into())),
                wire,
                "json column, string {s:?}"
            );
        }
    }

    #[test]
    fn csv_formatter_json_column_tells_strings_from_values() {
        let items = vec![
            json!({"id": 1, "v": "null"}),
            json!({"id": 2, "v": null}),
            json!({"id": 3, "v": "true"}),
            json!({"id": 4, "v": true}),
            json!({"id": 5, "v": "1"}),
            json!({"id": 6, "v": 1}),
            json!({"id": 7, "v": "hello"}),
        ];
        let c = compact(&items, &cfg());
        let out = CsvSchemaFormatter::new().format(&c);
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines[0], "[7]{id:int,v:json?}", "got: {out}");
        assert_eq!(lines[1], r#"1,"""null""""#);
        assert_eq!(lines[2], "2,null");
        assert_eq!(lines[3], r#"3,"""true""""#);
        assert_eq!(lines[4], "4,true");
        assert_eq!(lines[5], r#"5,"""1""""#);
        assert_eq!(lines[6], "6,1");
        assert_eq!(lines[7], "7,hello");
        // The string "true" and the bool true no longer share a wire form.
        assert_ne!(
            lines[3].split_once(',').unwrap().1,
            lines[4].split_once(',').unwrap().1
        );
    }

    #[test]
    fn estimate_matches_format_len() {
        let items = vec![json!({"a": 1}), json!({"a": 2})];
        let c = compact(&items, &cfg());
        let f = CsvSchemaFormatter::new();
        assert_eq!(f.estimate_bytes(&c), f.format(&c).len());
    }

    // ── Cross-formatter property: same input → smaller CSV than JSON ──
    // This is the headline value prop. If it doesn't hold for "obviously
    // tabular" input, the formatter is broken or the fixture is wrong.

    #[test]
    fn csv_smaller_than_json_for_tabular() {
        let items: Vec<Value> = (0..50)
            .map(|i| {
                json!({
                    "id": i,
                    "name": format!("user_{i}"),
                    "email": format!("user_{i}@example.com"),
                    "status": if i % 3 == 0 { "ok" } else { "pending" },
                })
            })
            .collect();
        let c = compact(&items, &cfg());
        let json_out = JsonFormatter::new().format(&c);
        let csv_out = CsvSchemaFormatter::new().format(&c);
        // CSV should beat the structured-JSON formatter (both
        // deduplicate the schema, so the win comes from removing
        // structural punctuation only — modest, but real).
        assert!(
            csv_out.len() < json_out.len(),
            "csv {} bytes vs json {} bytes",
            csv_out.len(),
            json_out.len()
        );
    }

    #[test]
    fn csv_substantially_smaller_than_raw_json() {
        // The headline value prop: CSV+schema beats naïve JSON
        // serialization of the same array (where every row repeats
        // every field name) by a wide margin.
        let items: Vec<Value> = (0..50)
            .map(|i| {
                json!({
                    "id": i,
                    "name": format!("user_{i}"),
                    "email": format!("user_{i}@example.com"),
                    "status": if i % 3 == 0 { "ok" } else { "pending" },
                })
            })
            .collect();
        let c = compact(&items, &cfg());
        let csv_out = CsvSchemaFormatter::new().format(&c);
        let raw_json = serde_json::to_string(&Value::Array(items.clone())).unwrap();
        assert!(
            csv_out.len() * 10 < raw_json.len() * 7,
            "csv {} bytes vs raw json {} bytes — expected >30% reduction",
            csv_out.len(),
            raw_json.len()
        );
    }

    // ── MarkdownKvFormatter ──

    #[test]
    fn markdown_kv_renders_table() {
        let items = vec![
            json!({"id": 1, "name": "alice"}),
            json!({"id": 2, "name": "bob"}),
        ];
        let c = compact(&items, &cfg());
        let out = MarkdownKvFormatter::new().format(&c);
        let lines: Vec<&str> = out.trim_end().lines().collect();
        assert!(lines[0].starts_with("[2]{"), "got line[0]: {}", lines[0]);
        assert!(lines[0].contains("id:int"));
        assert!(out.contains("- id: 1\n  name: alice\n"), "got: {out}");
        assert!(out.contains("- id: 2\n  name: bob\n"), "got: {out}");
    }

    #[test]
    fn markdown_kv_omits_missing_cells() {
        let items = vec![json!({"id": 1, "note": "has note"}), json!({"id": 2})];
        let c = compact(&items, &cfg());
        let out = MarkdownKvFormatter::new().format(&c);
        assert!(out.contains("note: has note"), "got: {out}");
        // Row 2 has no `note:` line at all.
        let row2 = out.split("- id: 2").nth(1).expect("row 2 present");
        assert!(!row2.contains("note:"), "got row2 tail: {row2}");
    }

    #[test]
    fn markdown_kv_quotes_ambiguous_strings() {
        let items = vec![
            json!({"id": 1, "msg": "line one\nline two"}),
            json!({"id": 2, "msg": "plain"}),
        ];
        let c = compact(&items, &cfg());
        let out = MarkdownKvFormatter::new().format(&c);
        assert!(
            out.contains(r#"msg: "line one\nline two""#),
            "multiline must be JSON-quoted, got: {out}"
        );
        assert!(out.contains("msg: plain\n"), "got: {out}");
    }

    #[test]
    fn markdown_kv_quotes_pathological_field_names() {
        // A newline in a key would inject fake row lines; ": " in a key
        // would split read-back at the wrong colon. Both get JSON-quoted
        // in the declaration and in every row line.
        let items = vec![
            json!({"bad\nkey": 1, "note: extra": "x"}),
            json!({"bad\nkey": 2, "note: extra": "y"}),
        ];
        let c = compact(&items, &cfg());
        let out = MarkdownKvFormatter::new().format(&c);
        assert!(!out.contains("bad\nkey"), "raw newline key leaked: {out}");
        assert!(out.contains(r#""bad\nkey""#), "got: {out}");
        assert!(out.contains(r#""note: extra": x"#), "got: {out}");
        let decl = out.lines().next().unwrap();
        assert!(decl.contains(r#""bad\nkey":int"#), "got decl: {decl}");
    }

    #[test]
    fn markdown_kv_plain_strings_unquoted() {
        let items = vec![
            json!({"id": 1, "name": "alice, the \"great\""}),
            json!({"id": 2, "name": "bob"}),
        ];
        let c = compact(&items, &cfg());
        let out = MarkdownKvFormatter::new().format(&c);
        // Commas and quotes are fine on a KV line — no CSV-style quoting.
        assert!(out.contains(r#"name: alice, the "great""#), "got: {out}");
    }

    #[test]
    fn markdown_kv_emits_ccr_marker() {
        let big = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=".repeat(8);
        let items = vec![
            json!({"id": 1, "blob": big.clone()}),
            json!({"id": 2, "blob": big.clone()}),
        ];
        let c = compact(&items, &cfg());
        let out = MarkdownKvFormatter::new().format(&c);
        assert!(out.contains("<<ccr:"), "got: {out}");
        assert!(out.contains(",base64,"));
    }

    #[test]
    fn markdown_kv_renders_buckets() {
        let items = vec![
            json!({"type": "user", "id": 1, "name": "alice"}),
            json!({"type": "user", "id": 2, "name": "bob"}),
            json!({"type": "order", "id": 99, "total": 50}),
            json!({"type": "order", "id": 100, "total": 75}),
        ];
        let c = compact(&items, &cfg());
        let out = MarkdownKvFormatter::new().format(&c);
        assert!(out.starts_with("__buckets:type"), "got: {out}");
        assert!(out.contains("__key:order"));
        assert!(out.contains("__key:user"));
        assert!(out.contains("  id:"), "got: {out}");
    }

    #[test]
    fn markdown_kv_drop_summary_opt_in() {
        let rows = vec![
            Row::new(vec![CellValue::Scalar(json!(1))]),
            Row::new(vec![CellValue::Scalar(json!(2))]),
        ];
        let c = Compaction::Table {
            schema: Schema {
                fields: vec![super::super::ir::FieldSpec {
                    name: "x".into(),
                    type_tag: "int".into(),
                    nullable: false,
                }],
            },
            rows,
            original_count: 5, // 3 dropped
        };
        let with_summary = MarkdownKvFormatter::new().with_drop_summary().format(&c);
        assert!(with_summary.contains("__dropped:3"));
        let without = MarkdownKvFormatter::new().format(&c);
        assert!(!without.contains("__dropped"));
    }

    #[test]
    fn markdown_kv_nested_cell_inline_json() {
        let items = vec![
            json!({"event": "batch", "payload": [{"x": 1}, {"x": 2}, {"x": 3}]}),
            json!({"event": "batch", "payload": [{"x": 4}, {"x": 5}]}),
        ];
        let c = compact(&items, &cfg());
        let out = MarkdownKvFormatter::new().format(&c);
        assert!(out.contains("_compaction"), "got: {out}");
    }

    #[test]
    fn markdown_kv_estimate_matches_format_len() {
        let items = vec![json!({"a": 1}), json!({"a": 2})];
        let c = compact(&items, &cfg());
        let f = MarkdownKvFormatter::new();
        assert_eq!(f.estimate_bytes(&c), f.format(&c).len());
    }

    #[test]
    fn markdown_kv_smaller_than_raw_json() {
        // KV repeats field names per row, so it loses to CSV on bytes —
        // but it should still beat naïve JSON (quotes + braces + commas).
        let items: Vec<Value> = (0..50)
            .map(|i| {
                json!({
                    "id": i,
                    "name": format!("user_{i}"),
                    "email": format!("user_{i}@example.com"),
                    "status": if i % 3 == 0 { "ok" } else { "pending" },
                })
            })
            .collect();
        let c = compact(&items, &cfg());
        let kv_out = MarkdownKvFormatter::new().format(&c);
        let raw_json = serde_json::to_string(&Value::Array(items.clone())).unwrap();
        assert!(
            kv_out.len() < raw_json.len(),
            "kv {} bytes vs raw json {} bytes",
            kv_out.len(),
            raw_json.len()
        );
    }
}
