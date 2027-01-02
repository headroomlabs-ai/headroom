//! Strict decoder for [`super::CsvSchemaFormatter`] output.
//!
//! Implements the wire grammar documented in [`super::formatter`] and
//! nothing else. [`decode`] is a total function: it returns exactly the
//! array the text encodes, or `None`; it never returns a partial or
//! guessed value and never panics on malformed input. The public Python
//! decoder (`headroom/transforms/compaction_codec.py`) implements the same
//! grammar, and the fixtures under `tests/parity/fixtures/compaction_codec/`
//! hold both to the same answers.
//!
//! [`decodes_to`] is the gate behind every "lossless" label: the rendered
//! *text* (not the IR it came from) must decode to the input exactly, with
//! [`same_json`] semantics (JSON type, object key order and the lexical
//! form of numbers all included).

use std::collections::{HashMap, HashSet};

use serde::de;
use serde_json::{Map, Number, Value};

/// Substrings that mark removed or offloaded content. A text holding any
/// of them, anywhere, cannot be reversed from the text alone.
pub const REMOVAL_MARKERS: [&str; 4] = [
    "<<ccr:",
    "__dropped:",
    "_ccr_dropped",
    "Retrieve more: hash=",
];

const CCR_PREFIX: &str = "<<ccr:";
/// Largest text the decoder reads.
pub const MAX_TEXT_BYTES: usize = 64 << 20;
/// Most `.`-separated segments in a column name.
pub const MAX_PATH_SEGMENTS: usize = 64;
/// Most renders nested inside one another through `table` cells.
pub const MAX_TABLE_NESTING: usize = 3;
/// Deepest JSON nesting a `json` cell may hold: `serde_json`'s own
/// recursion limit, so a deeper cell is "not JSON" in both decoders.
pub const MAX_JSON_DEPTH: usize = 127;
/// Most decoded output per character of text: every present cell is
/// charged its column path's segments, the objects `assign` allocates
/// along it, plus its value text (the legend string for a legend cell),
/// in characters, and decoding stops past this multiple of the text's
/// length. A long name or legend value repeated on every row cannot blow
/// the output up, and a deep path cannot allocate nested objects for free.
pub const MAX_EXPANSION: usize = 64;
/// JSON punctuation each object `assign` allocates adds to the decoded
/// output (`{"key":` and its closing `}`); charged per allocated object.
const OBJECT_CHARS: usize = 5;
/// Longest number token. Python refuses to parse longer integers by
/// default (`sys.int_info.str_digits_check_threshold` is 640), so both
/// decoders reject them instead of disagreeing.
pub const MAX_NUMBER_LEN: usize = 640;

/// Resolves the hash of a bare `<<ccr:HASH,KIND,SIZE>>` cell to the string
/// it replaced.
pub type CcrResolver<'r> = &'r dyn Fn(&str) -> Option<String>;

/// The array `text` encodes, or `None`.
pub fn decode(text: &str) -> Option<Vec<Value>> {
    decode_inner(text, None)
}

/// Like [`decode`], but a bare `<<ccr:HASH,...>>` cell in a `string` or
/// `json` column decodes to `resolve(HASH)`. Every other removal marker
/// still rejects the text. Used to check renders whose opaque cells live
/// in a CCR store: such a render is reversible *with the store*, which is
/// not what "lossless" means, so callers label it differently.
pub fn decode_with_ccr(text: &str, resolve: CcrResolver<'_>) -> Option<Vec<Value>> {
    decode_inner(text, Some(resolve))
}

/// True when `rendered` decodes, from the text alone, to exactly `items`.
pub fn decodes_to(rendered: &str, items: &[Value]) -> bool {
    decode(rendered).is_some_and(|d| same_items(&d, items))
}

/// True when `rendered` decodes to exactly `items` once its CCR cells are
/// resolved through `resolve`.
pub fn decodes_to_with_ccr(rendered: &str, items: &[Value], resolve: CcrResolver<'_>) -> bool {
    decode_with_ccr(rendered, resolve).is_some_and(|d| same_items(&d, items))
}

fn same_items(a: &[Value], b: &[Value]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| same_json(x, y))
}

/// Exact JSON equality: same type, same string, same number token
/// (`1`, `1.0` and `1e0` differ; this crate enables `arbitrary_precision`),
/// and objects with the same keys **in the same order**.
/// `serde_json::Value`'s own `==` ignores key order.
pub fn same_json(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .zip(y)
                    .all(|((ka, va), (kb, vb))| ka == kb && same_json(va, vb))
        }
        (Value::Array(x), Value::Array(y)) => same_items(x, y),
        _ => a == b,
    }
}

fn decode_inner(text: &str, ccr: Option<CcrResolver<'_>>) -> Option<Vec<Value>> {
    if text.len() > MAX_TEXT_BYTES {
        return None;
    }
    // A render never starts with `"`; text that does is read as one JSON
    // string wrapping a render (how tool results store one), and every
    // check below applies to the unwrapped text.
    if text.starts_with('"') {
        let inner: String = serde_json::from_str(text).ok()?;
        return decode_render(&inner, ccr);
    }
    decode_render(text, ccr)
}

fn decode_render(text: &str, ccr: Option<CcrResolver<'_>>) -> Option<Vec<Value>> {
    // serde_json reads these keys as numbers or raw values, Python as
    // object keys; the two decoders could not agree on such text.
    if text.contains(super::unique_keys::SERDE_PRIVATE_PREFIX) {
        return None;
    }
    let skip_ccr = ccr.is_some();
    if REMOVAL_MARKERS
        .iter()
        .any(|m| !(skip_ccr && *m == CCR_PREFIX) && text.contains(m))
    {
        return None;
    }
    let mut d = Decoder {
        ccr,
        budget: text.len(),
        spent: 0,
        cap: MAX_EXPANSION.saturating_mul(text.chars().count()),
    };
    let (rows, rest) = d.render(text, 0)?;
    rest.is_empty().then_some(rows)
}

struct Decoder<'r> {
    ccr: Option<CcrResolver<'r>>,
    /// Upper bound on rows: every record takes at least one byte, so a
    /// declared count above the text length can never be satisfied.
    budget: usize,
    /// Output charged so far, and its cap (see [`MAX_EXPANSION`]).
    spent: usize,
    cap: usize,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Int,
    Float,
    Bool,
    Str,
    Json,
    Null,
    Table,
}

struct Column {
    name: String,
    path: Vec<String>,
    /// Characters a present cell is charged for its path: segment
    /// characters plus per-object overhead for the nested objects
    /// `assign` allocates (at least one per allocated object, i.e.
    /// `1 + segment count`).
    path_cost: usize,
    kind: Kind,
    /// A bare cell may hold a whole JSON array or object.
    bare_json: bool,
    legend: Option<Vec<String>>,
}

/// One raw cell: whether it was quoted, and its (unescaped) text.
struct Cell {
    quoted: bool,
    text: String,
}

impl Decoder<'_> {
    fn render<'a>(&mut self, text: &'a str, nesting: usize) -> Option<(Vec<Value>, &'a str)> {
        match text.strip_prefix("__buckets:") {
            Some(after) => self.buckets(after, nesting),
            None => self.table(text, nesting),
        }
    }

    /// `__buckets:` cell LF `__order:` runs LF (`__key:` cell LF table){B}
    fn buckets<'a>(&mut self, text: &'a str, nesting: usize) -> Option<(Vec<Value>, &'a str)> {
        let (_discriminator, rest) = cell(text)?;
        let rest = rest.strip_prefix('\n')?.strip_prefix("__order:")?;
        let (line, mut rest) = rest.split_once('\n')?;
        let order = parse_runs(line, self.budget)?;
        let n_buckets = order.iter().max()? + 1;
        // Every bucket holds at least one row, so a larger index is
        // invalid; checked before `counts` is sized by it.
        if n_buckets > order.len() {
            return None;
        }
        let mut counts = vec![0usize; n_buckets];
        for &b in &order {
            counts[b] += 1;
        }
        if counts.contains(&0) {
            return None;
        }
        let mut tables = Vec::with_capacity(n_buckets);
        for count in counts {
            rest = rest.strip_prefix("__key:")?;
            let (_key, after) = cell(rest)?;
            let (rows, after) = self.table(after.strip_prefix('\n')?, nesting)?;
            if rows.len() != count {
                return None;
            }
            tables.push(rows.into_iter());
            rest = after;
        }
        let rows = order
            .iter()
            .map(|&b| tables[b].next())
            .collect::<Option<Vec<_>>>()?;
        Some((rows, rest))
    }

    /// header LF legend{K} record{N}
    fn table<'a>(&mut self, text: &'a str, nesting: usize) -> Option<(Vec<Value>, &'a str)> {
        let (header, mut rest) = text.split_once('\n')?;
        let (mut cols, n_rows, n_legends) = parse_header(header)?;
        if n_rows > self.budget {
            return None;
        }
        // Legend targets: string columns by name, each usable once.
        let mut open: HashMap<String, usize> = HashMap::new();
        if n_legends > 0 {
            open.extend(
                cols.iter()
                    .enumerate()
                    .filter(|(_, c)| c.kind == Kind::Str)
                    .map(|(i, c)| (c.name.clone(), i)),
            );
        }
        for _ in 0..n_legends {
            let (line, after) = rest.split_once('\n')?;
            let (i, legend) = parse_legend(&open, line)?;
            open.remove(cols[i].name.as_str());
            cols[i].legend = Some(legend);
            rest = after;
        }
        // Each record takes at least one byte of what is left.
        let mut rows = Vec::with_capacity(n_rows.min(rest.len()));
        for _ in 0..n_rows {
            let (record, after) = self.record(rest, &cols, nesting)?;
            rows.push(record);
            rest = after;
        }
        Some((rows, rest))
    }

    fn record<'a>(
        &mut self,
        mut text: &'a str,
        cols: &[Column],
        nesting: usize,
    ) -> Option<(Value, &'a str)> {
        let mut rec = Map::new();
        if cols.is_empty() {
            return Some((Value::Object(rec), text.strip_prefix('\n')?));
        }
        for (i, col) in cols.iter().enumerate() {
            let (raw, after) = if col.bare_json && text.starts_with(['[', '{']) {
                json_cell(text)?
            } else {
                cell(text)?
            };
            if let Some(v) = self.value(raw, col, nesting)? {
                assign(&mut rec, &col.path, v)?;
            }
            let sep = if i + 1 == cols.len() { '\n' } else { ',' };
            text = after.strip_prefix(sep)?;
        }
        Some((Value::Object(rec), text))
    }

    /// `Some(None)` = key absent; `None` = reject the whole text.
    fn value(&mut self, cell: Cell, col: &Column, nesting: usize) -> Option<Option<Value>> {
        if !cell.quoted && cell.text.is_empty() {
            return Some(None);
        }
        if let Some(legend) = &col.legend {
            if !cell.quoted && cell.text != "null" {
                let s = legend.get(parse_decimal(&cell.text)?)?;
                self.charge(col.path_cost + s.chars().count())?;
                return Some(Some(Value::String(s.clone())));
            }
        }
        self.charge(col.path_cost + cell.text.chars().count())?;
        if !cell.quoted && cell.text == "null" {
            return Some(Some(Value::Null));
        }
        if col.legend.is_some() {
            return Some(Some(Value::String(cell.text)));
        }
        if !cell.quoted && cell.text.starts_with(CCR_PREFIX) {
            if !matches!(col.kind, Kind::Str | Kind::Json) {
                return None;
            }
            let resolve = self.ccr?;
            return Some(Some(Value::String(resolve(ccr_hash(&cell.text)?)?)));
        }
        let v = match (col.kind, cell.quoted) {
            (Kind::Str, _) => Value::String(cell.text),
            (Kind::Int | Kind::Float, false) => number(&cell.text)?,
            (Kind::Bool, false) => match cell.text.as_str() {
                "true" => Value::Bool(true),
                "false" => Value::Bool(false),
                _ => return None,
            },
            (Kind::Json, _) => match strict_json(&cell.text)? {
                Some(v) => {
                    // A legacy renderer put generated nested tables in
                    // `json` cells as `{"_compaction": ...}` objects, so an
                    // object of that shape cannot be told apart from data.
                    if v.as_object().is_some_and(|o| o.contains_key("_compaction")) {
                        return None;
                    }
                    v
                }
                None => Value::String(cell.text),
            },
            (Kind::Table, true) => {
                if nesting >= MAX_TABLE_NESTING {
                    return None;
                }
                let (rows, rest) = self.render(&cell.text, nesting + 1)?;
                if !rest.is_empty() {
                    return None;
                }
                Value::Array(rows)
            }
            _ => return None,
        };
        Some(Some(v))
    }
}

impl Decoder<'_> {
    /// Charge `n` characters of output; `None` once past the cap.
    fn charge(&mut self, n: usize) -> Option<()> {
        self.spent = self.spent.saturating_add(n);
        (self.spent <= self.cap).then_some(())
    }
}

/// `[N]{decl,...}` optionally followed by ` __dict:K`.
fn parse_header(line: &str) -> Option<(Vec<Column>, usize, usize)> {
    if line.contains('\r') {
        return None;
    }
    let (count, rest) = line.strip_prefix('[')?.split_once("]{")?;
    let (count, marked) = match count.strip_suffix('+') {
        Some(count) => (count, true),
        None => (count, false),
    };
    let n_rows = parse_decimal(count)?;
    let (body, n_legends) = match rest.strip_suffix('}') {
        Some(body) => (body, 0),
        None => {
            let (body, k) = rest.rsplit_once("} __dict:")?;
            let k = parse_decimal(k)?;
            (k > 0).then_some((body, k))?
        }
    };
    if body.is_empty() {
        return (n_legends == 0 && !marked).then_some((Vec::new(), n_rows, 0));
    }
    let cols = body
        .split(',')
        .map(|decl| {
            let (name, tag) = decl.rsplit_once(':')?;
            let kind = match tag.strip_suffix('?').unwrap_or(tag) {
                "int" => Kind::Int,
                "float" => Kind::Float,
                "bool" => Kind::Bool,
                "string" => Kind::Str,
                "json" => Kind::Json,
                "null" => Kind::Null,
                "table" => Kind::Table,
                _ => return None,
            };
            let path: Vec<String> = name.split('.').map(str::to_string).collect();
            if path.len() > MAX_PATH_SEGMENTS {
                return None;
            }
            let path_chars: usize = path.iter().map(|s| s.chars().count()).sum();
            // Empty path segments are legacy-read compatible (older
            // producers emitted `:int` / `meta.:int`); `path_cost` still
            // charges every allocated object, empty-segment levels
            // included, so they cannot bypass the expansion budget. New
            // tables never author them (see the compactor).
            Some(Column {
                name: name.to_string(),
                path_cost: path_chars + OBJECT_CHARS * (1 + path.len()),
                path,
                kind,
                bare_json: marked && kind == Kind::Json,
                legend: None,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    let mut names = HashSet::with_capacity(cols.len());
    if !cols.iter().all(|c| names.insert(c.name.as_str())) {
        return None; // a repeated column name
    }
    // `+` marks a `table` column or bare arrays and objects in a `json` one.
    let has = |kind| cols.iter().any(|c: &Column| c.kind == kind);
    if (marked && !has(Kind::Table) && !has(Kind::Json)) || (!marked && has(Kind::Table)) {
        return None;
    }
    Some((cols, n_rows, n_legends))
}

/// `@name=["v0","v1",...]`, split at the first `=`: `name` must be a
/// column in `open` (string columns without a legend yet) and the rest a
/// JSON array of strings. A column whose name holds `=` has no legend.
fn parse_legend(open: &HashMap<String, usize>, line: &str) -> Option<(usize, Vec<String>)> {
    if line.contains('\r') {
        return None; // JSON would take a trailing CR as whitespace
    }
    let (name, payload) = line.strip_prefix('@')?.split_once('=')?;
    let &i = open.get(name)?;
    let Some(Value::Array(items)) = strict_json(payload)? else {
        return None;
    };
    let strings = items
        .into_iter()
        .map(|v| match v {
            Value::String(s) => Some(s),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    Some((i, strings))
}

/// One CSV cell from the start of `text`; returns it and the text after.
/// A bare cell runs to the next `,` or LF and may not hold `"` or CR; a
/// quoted cell keeps CR and LF verbatim and must be closed.
fn cell(text: &str) -> Option<(Cell, &str)> {
    if let Some(body) = text.strip_prefix('"') {
        let mut value = String::new();
        let mut rest = body;
        loop {
            let q = rest.find('"')?;
            value.push_str(&rest[..q]);
            rest = &rest[q + 1..];
            match rest.strip_prefix('"') {
                Some(after) => {
                    value.push('"');
                    rest = after;
                }
                None => {
                    return Some((
                        Cell {
                            quoted: true,
                            text: value,
                        },
                        rest,
                    ))
                }
            }
        }
    }
    // A CCR marker holds commas; it runs to its closing `>>`, on the same
    // line. (Only `decode_with_ccr` gets this far with one.)
    let end = if text.starts_with(CCR_PREFIX) {
        ccr_marker_end(text)?
    } else {
        text.find([',', '\n']).unwrap_or(text.len())
    };
    let raw = &text[..end];
    if raw.contains(['"', '\r']) {
        return None;
    }
    Some((
        Cell {
            quoted: false,
            text: raw.to_string(),
        },
        &text[end..],
    ))
}

/// A bare JSON array or object from the start of `text`, up to the bracket
/// that closes it; `None` when a line break or the end comes first.
fn json_cell(text: &str) -> Option<(Cell, &str)> {
    let (mut depth, mut in_string, mut escaped) = (0usize, false, false);
    for (i, b) in text.bytes().enumerate() {
        match b {
            b'\n' | b'\r' => return None,
            _ if escaped => escaped = false,
            b'\\' if in_string => escaped = true,
            b'"' => in_string = !in_string,
            b'[' | b'{' if !in_string => depth += 1,
            b']' | b'}' if !in_string => {
                depth -= 1;
                if depth == 0 {
                    let (raw, rest) = text.split_at(i + 1);
                    let cell = Cell {
                        quoted: false,
                        text: raw.to_string(),
                    };
                    return Some((cell, rest));
                }
            }
            _ => {}
        }
    }
    None
}

/// Index just past the first `>>` in `text`, or `None` when an LF (or
/// the end) comes first. Scans only the marker itself, so a line of many
/// markers stays linear.
fn ccr_marker_end(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut i = 0;
    loop {
        i += text[i..].find(['>', '\n'])?;
        if bytes[i] == b'\n' {
            return None;
        }
        if bytes.get(i + 1) == Some(&b'>') {
            return Some(i + 2);
        }
        i += 1;
    }
}

/// `index ["*" count] ("," index ["*" count])*`, expanded to one bucket
/// index per row; at most `budget` rows.
fn parse_runs(line: &str, budget: usize) -> Option<Vec<usize>> {
    let mut order = Vec::new();
    for run in line.split(',') {
        let (index, count) = match run.split_once('*') {
            Some((i, c)) => (parse_decimal(i)?, parse_decimal(c)?),
            None => (parse_decimal(run)?, 1),
        };
        if count == 0 || order.len() + count > budget {
            return None;
        }
        order.extend(std::iter::repeat(index).take(count));
    }
    Some(order)
}

/// `0` or a digit string without a leading zero.
fn parse_decimal(s: &str) -> Option<usize> {
    let canonical = s == "0" || (s.starts_with(|c: char| ('1'..='9').contains(&c)));
    (canonical && s.len() <= 18 && s.bytes().all(|b| b.is_ascii_digit()))
        .then(|| s.parse().ok())
        .flatten()
}

/// The hash in a cell that is exactly `<<ccr:HASH,KIND,SIZE>>`.
fn ccr_hash(cell: &str) -> Option<&str> {
    let inner = cell.strip_prefix(CCR_PREFIX)?.strip_suffix(">>")?;
    let mut parts = inner.split(',');
    let hash = parts.next()?;
    let ok = !hash.is_empty()
        && hash.bytes().all(|b| b.is_ascii_hexdigit())
        && parts.next().is_some()
        && parts.next().is_some()
        && parts.next().is_none();
    ok.then_some(hash)
}

/// A bare JSON number token (RFC 8259 grammar, at most
/// [`MAX_NUMBER_LEN`] bytes), kept lexically.
fn number(s: &str) -> Option<Value> {
    if s.len() > MAX_NUMBER_LEN || !is_json_number(s) {
        return None;
    }
    serde_json::from_str::<Number>(s).ok().map(Value::Number)
}

fn is_json_number(s: &str) -> bool {
    let b = s.as_bytes();
    let mut i = usize::from(b.first() == Some(&b'-'));
    let digits = |i: &mut usize| {
        let start = *i;
        while *i < b.len() && b[*i].is_ascii_digit() {
            *i += 1;
        }
        *i - start
    };
    match b.get(i) {
        Some(b'0') => i += 1,
        Some(b'1'..=b'9') => {
            digits(&mut i);
        }
        _ => return false,
    }
    if b.get(i) == Some(&b'.') {
        i += 1;
        if digits(&mut i) == 0 {
            return false;
        }
    }
    if matches!(b.get(i), Some(b'e' | b'E')) {
        i += 1;
        if matches!(b.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        if digits(&mut i) == 0 {
            return false;
        }
    }
    i == b.len()
}

/// Parse `s` as strict JSON (RFC 8259: no `NaN`, no lone surrogates,
/// nesting at most [`MAX_JSON_DEPTH`]). `Some(None)` = not JSON;
/// `None` = JSON holding a number token longer than [`MAX_NUMBER_LEN`] as
/// serde_json writes it (`1e5` becomes `1e+5`; Python measures the same)
/// or a `$serde_json::private::` object key, which rejects the whole text.
fn strict_json(s: &str) -> Option<Option<Value>> {
    // Python reads such a key as a key, serde_json as a number or raw
    // value: the decoders could not agree, so the whole text is rejected.
    if super::unique_keys::has_serde_private_key(s) {
        return None;
    }
    let Ok(v) = serde_json::from_str::<Value>(s) else {
        return Some(None);
    };
    // Read from the text, not `v`: a repeated key's earlier value is gone
    // from `v`, but Python sees its number tokens too.
    numbers_fit(s).then_some(Some(v))
}

/// True when every number token in valid JSON `s`, including those of
/// members a repeated key overwrites, is at most [`MAX_NUMBER_LEN`] bytes
/// as serde_json holds it.
fn numbers_fit(s: &str) -> bool {
    let mut de = serde_json::Deserializer::from_str(s);
    de::DeserializeSeed::deserialize(NumbersFit, &mut de).is_ok()
}

/// With `arbitrary_precision`, serde_json hands each number to a visitor
/// as a one-entry map under this key, its value the number's text.
/// [`strict_json`] has already rejected text holding the key itself.
const SERDE_NUMBER_KEY: &str = "$serde_json::private::Number";

#[derive(Clone, Copy)]
struct NumbersFit;

impl<'de> de::DeserializeSeed<'de> for NumbersFit {
    type Value = ();

    fn deserialize<D: de::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_any(self)
    }
}

impl<'de> de::Visitor<'de> for NumbersFit {
    type Value = ();

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_bool<E>(self, _: bool) -> Result<(), E> {
        Ok(())
    }

    fn visit_i64<E>(self, _: i64) -> Result<(), E> {
        Ok(())
    }

    fn visit_u64<E>(self, _: u64) -> Result<(), E> {
        Ok(())
    }

    fn visit_f64<E>(self, _: f64) -> Result<(), E> {
        Ok(())
    }

    fn visit_str<E>(self, _: &str) -> Result<(), E> {
        Ok(())
    }

    fn visit_unit<E>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while seq.next_element_seed(NumbersFit)?.is_some() {}
        Ok(())
    }

    fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while let Some(key) = map.next_key::<String>()? {
            if key == SERDE_NUMBER_KEY {
                let number: String = map.next_value()?;
                if number.len() > MAX_NUMBER_LEN {
                    return Err(de::Error::custom("number token too long"));
                }
            } else {
                map.next_value_seed(NumbersFit)?;
            }
        }
        Ok(())
    }
}

/// Set `v` at `path`, creating parent objects. Writing over an existing
/// key, or through a value that is not an object, rejects the text.
fn assign(rec: &mut Map<String, Value>, path: &[String], v: Value) -> Option<()> {
    let (last, parents) = path.split_last()?;
    let mut cur = rec;
    for key in parents {
        cur = cur
            .entry(key.clone())
            .or_insert_with(|| Value::Object(Map::new()))
            .as_object_mut()?;
    }
    if cur.contains_key(last) {
        return None;
    }
    cur.insert(last.clone(), v);
    Some(())
}

#[cfg(test)]
mod tests {
    use super::super::{compact, CompactConfig, CsvSchemaFormatter, Formatter};
    use super::*;
    use serde_json::json;

    fn render(items: &[Value]) -> String {
        CsvSchemaFormatter::new().format(&compact(items, &CompactConfig::default()))
    }

    fn rows(n: usize, f: impl Fn(usize) -> Value) -> Vec<Value> {
        (0..n).map(f).collect()
    }

    #[test]
    fn a_plain_table_round_trips() {
        let items = rows(
            6,
            |i| json!({"id": i, "name": format!("n{i}"), "ok": i % 2 == 0, "score": i as f64 + 0.5}),
        );
        assert!(decodes_to(&render(&items), &items));
    }

    #[test]
    fn tricky_strings_round_trip() {
        let strings = [
            "",
            "null",
            "a,b",
            "say \"hi\"",
            "line\nbreak",
            "cr\r\nlf",
            " pad ",
        ];
        let items = rows(strings.len(), |i| json!({"id": i, "s": strings[i]}));
        assert!(decodes_to(&render(&items), &items));
    }

    #[test]
    fn missing_keys_and_nulls_stay_distinct() {
        let items = vec![
            json!({"id": 1, "x": null}),
            json!({"id": 2}),
            json!({"id": 3, "x": "v"}),
            json!({"id": 4, "x": "w"}),
        ];
        assert!(decodes_to(&render(&items), &items));
    }

    #[test]
    fn flattened_nested_objects_round_trip() {
        let items = rows(
            5,
            |i| json!({"id": i, "meta": {"owner": format!("o{i}"), "n": i}}),
        );
        let text = render(&items);
        assert!(text.contains("meta."), "{text}");
        assert!(decodes_to(&text, &items));
    }

    #[test]
    fn key_order_is_part_of_exactness() {
        let a: Value = serde_json::from_str(r#"{"b":1,"a":2}"#).unwrap();
        let b: Value = serde_json::from_str(r#"{"a":2,"b":1}"#).unwrap();
        assert_eq!(a, b, "serde_json's == ignores key order");
        assert!(!same_json(&a, &b));
        let items = rows(4, |i| {
            serde_json::from_str(&format!(r#"{{"zeta":{i},"alpha":"x{i}"}}"#)).unwrap()
        });
        let text = render(&items);
        assert!(text.starts_with("[4]{zeta:int,alpha:string}"), "{text}");
        assert!(decodes_to(&text, &items));
    }

    #[test]
    fn number_tokens_are_kept_lexically() {
        let parsed: Vec<Value> =
            serde_json::from_str(r#"[{"n":1.0},{"n":1e3},{"n":-0},{"n":12345678901234567890123}]"#)
                .unwrap();
        let text = render(&parsed);
        assert!(decodes_to(&text, &parsed), "{text}");
        let other: Vec<Value> =
            serde_json::from_str(r#"[{"n":1},{"n":1000},{"n":0},{"n":12345678901234567890123}]"#)
                .unwrap();
        assert!(!decodes_to(&text, &other));
    }

    fn mixed(i: usize) -> Value {
        if i % 2 == 0 {
            json!({"kind": "a", "id": i, "alpha": i})
        } else {
            json!({"kind": "b", "id": i, "beta": format!("b{i}"), "gamma": i})
        }
    }

    #[test]
    fn interleaved_buckets_round_trip_in_order() {
        let interleaved = rows(12, mixed);
        let text = render(&interleaved);
        assert!(text.starts_with("__buckets:"), "{text}");
        assert!(text.contains("\n__order:0,1,0,1"), "{text}");
        assert!(decodes_to(&text, &interleaved));
    }

    #[test]
    fn legacy_buckets_without_an_order_line_are_rejected() {
        let legacy = "__buckets:kind\n__key:a\n[1]{kind:string}\na\n__key:b\n[1]{kind:string}\nb\n";
        assert_eq!(decode(legacy), None);
    }

    #[test]
    fn a_dotted_key_is_not_read_back_as_a_path() {
        let items = rows(5, |i| json!({"id": i, "a.b": i}));
        assert!(!decodes_to(&render(&items), &items));
    }

    #[test]
    fn a_very_deep_dotted_key_fails_without_building_it() {
        let key = format!("{}b", "a.".repeat(100_000));
        assert_eq!(decode(&format!("[1]{{{key}:int}}\n1\n")), None);
    }

    #[test]
    fn nested_tables_round_trip_through_table_cells() {
        let items = rows(
            6,
            |n| json!({"n": n, "rec": rows(4, |i| json!({"id": i, "v": format!("{n}.{i}")}))}),
        );
        let text = render(&items);
        assert!(text.contains(":table}"), "{text}");
        assert!(decodes_to(&text, &items), "{text}");
    }

    #[test]
    fn nested_buckets_round_trip_in_order() {
        let items = rows(6, |n| json!({"n": n, "rec": rows(12, mixed)}));
        let text = render(&items);
        assert!(text.contains("__order:"), "{text}");
        assert!(decodes_to(&text, &items), "{text}");
    }

    #[test]
    fn a_literal_envelope_object_is_rejected_not_replaced() {
        let cell =
            r#"{"_compaction":"table","_schema":[{"name":"x"}],"_rows":[[1]],"label":"raw"}"#;
        let text = format!("[1]{{v:json}}\n\"{}\"\n", cell.replace('"', "\"\""));
        assert_eq!(decode(&text), None);
    }

    #[test]
    fn a_multiline_cell_cannot_forge_a_bucket() {
        let note = "hello\n__key:payload\n[1]{bogus:string}\nbye";
        let mut items = rows(12, mixed);
        items[2]["note"] = json!(note);
        let text = render(&items);
        assert!(decodes_to(&text, &items), "{text}");
        let forged = "__buckets:kind\n__order:0,1\n__key:a\n[1]{kind:string,note:string}\n\
                      a,\"hello\n__key:payload\n[1]{bogus:string}\nbye\"\n";
        assert_eq!(decode(forged), None, "one bucket table is missing");
    }

    #[test]
    fn removal_markers_reject_the_text_anywhere() {
        for text in [
            "[1]{a:int} __dropped:2\n1\n",
            "__buckets:k __dropped:1\n__order:0\n__key:a\n[1]{k:string}\na\n",
            "__buckets:k\n__order:0\n__key:<<ccr:abc,string,1B>>\n[1]{k:string}\na\n",
            "[1]{a:string}\n\"quoted <<ccr:abc,string,1B>>\"\n",
            "[1]{a:json}\n\"{\"\"_ccr_dropped\"\":1}\"\n",
        ] {
            assert_eq!(decode(text), None, "{text:?}");
        }
    }

    #[test]
    fn malformed_text_is_rejected() {
        for text in [
            "[1]{a:string}\n\"open\n",
            "[1]{a:string}\nx\nextra\n",
            "[1]{a:string}\nx",
            "[1]{a:string}\nx\r\n",
            "[2]{a:string}\nx\n",
            "[1]{a:string}\na\"b\n",
            "[1]{a:bool}\nyes\n",
            "[1]{a:int}\n1_000\n",
            "[1]{a:int}\n\"1\"\n",
            "[1]{a:wat}\nx\n",
            "[1]{a}\nx\n",
            "[01]{a:int}\n1\n",
            "[1]{a:int,a:int}\n1,2\n",
            "[1]{a:int,a.b:int}\n1,2\n",
            "[1+]{t:table}\n\"[1]{x:int}\n1\nextra\"\n",
            // Bucket index far past the rows: rejected before anything is
            // sized by it (it used to abort on allocation).
            "__buckets:k\n__order:999999999999999999\n__key:a\n[1]{k:string}\na\n",
            "[0]{a:string,a:string}\n",
        ] {
            assert_eq!(decode(text), None, "{text:?}");
        }
    }

    #[test]
    fn a_legend_line_of_equals_signs_is_linear() {
        let text = format!("[0]{{a:string}} __dict:1\n@{}\n", "=".repeat(200_000));
        let start = std::time::Instant::now();
        assert_eq!(decode(&text), None);
        assert!(start.elapsed().as_secs_f64() < 1.0, "{:?}", start.elapsed());
    }

    #[test]
    fn serde_private_keys_are_rejected() {
        // With arbitrary_precision, serde_json reads these objects as a
        // number or raw value; Python reads an object.
        for cell in [
            r#"{""$serde_json::private::Number"":""1""}"#,
            r#"{""$serde_json::private::RawValue"":""[1]""}"#,
            r#"{""\u0024serde_json::private::Number"":""1""}"#,
        ] {
            assert_eq!(decode(&format!("[1]{{v:json}}\n\"{cell}\"\n")), None);
        }
    }

    #[test]
    fn decoded_output_is_bounded_by_the_text() {
        let name = "k".repeat(20_000);
        let text = format!("[5000]{{{name}:string}}\n{}", "x\n".repeat(5000));
        assert_eq!(decode(&text), None);
    }

    #[test]
    fn a_table_column_needs_the_nested_mark() {
        // Without the mark, a decoder from before `table` columns would read
        // the nested render as a string; with it, such a decoder rejects.
        let unmarked = "[1]{t:table}\n\"[2]{x:int}\n1\n2\n\"\n";
        assert_eq!(decode(unmarked), None);
        let marked = "[1+]{t:table}\n\"[2]{x:int}\n1\n2\n\"\n";
        assert_eq!(
            decode(marked),
            Some(vec![json!({"t": [{"x": 1}, {"x": 2}]})])
        );
        assert_eq!(
            decode("[1+]{x:int}\n1\n"),
            None,
            "mark without a table column"
        );
    }

    #[test]
    fn one_json_string_wrapper_is_peeled_and_checked() {
        let wrapped = serde_json::to_string("[1]{x:int}\n7\n").unwrap();
        assert_eq!(decode(&wrapped), Some(vec![json!({"x": 7})]));
        // The checks apply to the unwrapped text, where escapes are gone.
        assert_eq!(decode(r#""[1]{x:string}\n\u003c<ccr:abc>>\n""#), None);
        let twice = serde_json::to_string(&wrapped).unwrap();
        assert_eq!(decode(&twice), None);
    }

    #[test]
    fn header_and_legend_lines_hold_no_cr() {
        assert_eq!(decode("[1]{p:string} __dict:1\n@p=[\"x\"]\r\n0\n"), None);
        assert_eq!(decode("[1]{a\rb:int}\n1\n"), None);
    }

    #[test]
    fn json_cells_nest_at_most_max_json_depth() {
        // MAX_JSON_DEPTH mirrors serde_json's recursion limit; Python
        // enforces the same constant itself.
        let nested = |d: usize| format!("{}{}", "[".repeat(d), "]".repeat(d));
        assert!(matches!(
            strict_json(&nested(MAX_JSON_DEPTH)),
            Some(Some(_))
        ));
        assert_eq!(strict_json(&nested(MAX_JSON_DEPTH + 1)), Some(None));
    }

    #[test]
    fn ccr_cells_resolve_only_through_a_resolver() {
        let text = "[1]{id:int,blob:string}\n1,<<ccr:abc123,base64,2.0KB>>\n";
        assert_eq!(decode(text), None);
        let resolve = |h: &str| (h == "abc123").then(|| "PAYLOAD".to_string());
        assert_eq!(
            decode_with_ccr(text, &resolve),
            Some(vec![json!({"id": 1, "blob": "PAYLOAD"})])
        );
    }

    #[test]
    fn many_ccr_cells_on_one_line_are_linear() {
        // Scaling, not wall time, so a slow or unoptimised build passes:
        // eight times the cells must cost well under the 64x a quadratic
        // scan tends to (best of three runs each). Measured: linear
        // 10-11x, the old quadratic scan 32-46x, debug and release.
        let time = |n: usize| {
            let cols: Vec<String> = (0..n).map(|i| format!("c{i}:string")).collect();
            let cells = vec!["<<ccr:ab,x,1B>>"; n].join(",");
            let text = format!("[1]{{{}}}\n{cells}\n", cols.join(","));
            let resolve = |h: &str| (h == "ab").then(|| "v".to_string());
            (0..3)
                .map(|_| {
                    let start = std::time::Instant::now();
                    let rows = decode_with_ccr(&text, &resolve).expect("decodes");
                    assert_eq!(rows[0]["c7"], json!("v"));
                    start.elapsed().as_secs_f64()
                })
                .fold(f64::INFINITY, f64::min)
        };
        let (small, large) = (time(10_000), time(80_000));
        assert!(large < 20.0 * small, "10k: {small:.3}s, 80k: {large:.3}s");
    }

    #[test]
    fn a_different_array_fails() {
        let items = rows(5, |i| json!({"id": i}));
        let mut other = items.clone();
        other[2] = json!({"id": 99});
        assert!(!decodes_to(&render(&items), &other));
    }

    #[test]
    fn legacy_empty_path_segment_tables_still_decode_within_budget() {
        // Older SmartCrusher releases emitted `:int` / `meta.:int`; the
        // decoder still reads them and charges every allocated object.
        let text = format!("[40]{{:int}}\n{}", "1\n".repeat(40));
        assert_eq!(decode(&text), Some(vec![json!({"": 1}); 40]));
        let text = format!("[40]{{meta.:int}}\n{}", "1\n".repeat(40));
        assert_eq!(decode(&text), Some(vec![json!({"meta": {"": 1}}); 40]));
        assert_eq!(
            decode("[1]{a..b:string}\nx\n"),
            Some(vec![json!({"a": {"": {"b": "x"}}})])
        );
        // A deep empty-segment table still charges `5 * (1 + segments)`
        // per cell, so 40 short rows overflow the 64x budget instead of
        // allocating 64 nested objects for free per row.
        let deep = ".".repeat(MAX_PATH_SEGMENTS - 1);
        let text = format!("[40]{{{deep}:int}}\n{}", "1\n".repeat(40));
        assert_eq!(decode(&text), None);
    }

    #[test]
    fn deep_path_cells_are_charged_per_allocated_object() {
        // A 64-segment name is legal (see the parity fixtures) and each
        // present cell allocates 64 nested objects. Before the fix a cell
        // was charged only its path characters (64) and empty value (0),
        // so these 50 short rows stayed under the 64x cap; charging the
        // allocated objects rejects the render.
        let name = vec!["a"; MAX_PATH_SEGMENTS].join(".");
        let text = format!("[50]{{{name}:string}}\n{}", "\"\"\n".repeat(50));
        assert_eq!(decode(&text), None);
    }

    #[test]
    fn legend_cells_are_charged_for_the_paths_objects() {
        // A legend cell charges the same path/object cost as a literal
        // cell: 80 bare indices into an empty legend value stay under the
        // old path-chars-only charge but overflow the per-object charge.
        let name = vec!["a"; MAX_PATH_SEGMENTS].join(".");
        let mut text = format!("[80]{{{name}:string}} __dict:1\n@{name}=[\"\"]\n");
        text.push_str(&"0\n".repeat(80));
        assert_eq!(decode(&text), None);
    }
}
