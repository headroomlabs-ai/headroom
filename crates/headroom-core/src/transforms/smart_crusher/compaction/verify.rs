//! Round-trip check for [`super::CsvSchemaFormatter`] output.
//!
//! The lossless branch of `SmartCrusher::crush_array` ships the rendered
//! `[N]{col:type,...}` text in place of the array and tells the caller
//! nothing was dropped. [`decodes_to`] holds it to that: it decodes the
//! rendered *text* (not the IR it came from) back into JSON values and
//! compares them, in order, with the input items. Any difference — a
//! reordered bucket, a missing key read back as `null`, a key that holds
//! a `.` read back as a nested path, an escaping bug nobody thought of —
//! fails the check, and the caller treats the render as not lossless.
//!
//! Decoding follows the cell contract documented in Python's
//! `headroom/transforms/compaction_codec.py` (bare empty = missing key,
//! bare `null` = JSON null, quoted = the string itself, `json` columns
//! parsed as JSON, dotted names un-flattened). Two extensions:
//!
//! - A `json` cell holding a nested `{"_compaction":"table",...}` or
//!   `{"_compaction":"buckets",...}` render decodes to the array it stands
//!   for (bucket rows in the order written, so a regrouped array fails).
//! - A bare `<<ccr:HASH,kind,size>>` cell is an opaque blob whose bytes
//!   live in the CCR store, not in the text. It cannot be checked from
//!   the text, so it is accepted when the input has a string at that
//!   position; every other cell is still checked.

use serde_json::{Map, Value};

const CCR_PREFIX: &str = "<<ccr:";

/// Most `.`-separated segments a column name may have. A dotted key
/// decodes to one nested object per segment; a key with thousands would
/// build (and recursively drop) a value deep enough to exhaust the stack,
/// so such a render is treated as not lossless.
const MAX_PATH_DEPTH: usize = 64;

fn column_path(name: &str) -> Option<Vec<String>> {
    let path: Vec<String> = name.split('.').map(str::to_string).collect();
    (path.len() <= MAX_PATH_DEPTH).then_some(path)
}

/// True when `rendered` decodes back to exactly `items`.
pub fn decodes_to(rendered: &str, items: &[Value]) -> bool {
    decode(rendered, items).is_some_and(|decoded| decoded == items)
}

/// One decoded cell.
enum Cell {
    Missing,
    Value(Value),
    /// A CCR-backed opaque blob: compared by position, not by value.
    Opaque,
}

struct Column {
    path: Vec<String>,
    kind: String,
}

fn decode(rendered: &str, items: &[Value]) -> Option<Vec<Value>> {
    let mut rest = rendered;
    let mut out = Vec::with_capacity(items.len());
    if let Some(after) = rest.strip_prefix("__buckets:") {
        rest = after.split_once('\n')?.1;
        while !rest.is_empty() {
            rest = rest.strip_prefix("__key:")?.split_once('\n')?.1;
            rest = table(rest, items.get(out.len()..)?, &mut out)?;
        }
    } else {
        rest = table(rest, items, &mut out)?;
    }
    rest.is_empty().then_some(out)
}

/// Decode one `[N]{...}` table from the start of `text` into `out`,
/// returning the text after it. `originals` lines up with the rows and
/// supplies the values of opaque cells.
fn table<'a>(text: &'a str, originals: &[Value], out: &mut Vec<Value>) -> Option<&'a str> {
    let (header, mut rest) = text.split_once('\n')?;
    let (cols, rows) = parse_header(header)?;
    for i in 0..rows {
        let (cells, after) = parse_row(rest, &cols)?;
        rest = after;
        out.push(record(&cols, cells, originals.get(i)?)?);
    }
    Some(rest)
}

/// `[N]{name:type,name:type?}` → columns and the row count. Anything after
/// the closing brace (`__dropped:k`) means rows were dropped: not lossless.
fn parse_header(line: &str) -> Option<(Vec<Column>, usize)> {
    let (count, body) = line.strip_prefix('[')?.split_once("]{")?;
    let body = body.strip_suffix('}')?;
    let rows = count.parse().ok()?;
    let cols = body
        .split(',')
        .map(|decl| {
            let (name, kind) = decl.rsplit_once(':')?;
            Some(Column {
                path: column_path(name)?,
                kind: kind.trim_end_matches('?').to_string(),
            })
        })
        .collect::<Option<Vec<_>>>()?;
    Some((cols, rows))
}

/// One CSV row with exactly `cols.len()` cells, ending in `\n`.
fn parse_row<'a>(mut text: &'a str, cols: &[Column]) -> Option<(Vec<Cell>, &'a str)> {
    let mut cells = Vec::with_capacity(cols.len());
    for (i, col) in cols.iter().enumerate() {
        let (cell, after) = parse_cell(text, col)?;
        cells.push(cell);
        let sep = if i + 1 == cols.len() { '\n' } else { ',' };
        text = after.strip_prefix(sep)?;
    }
    Some((cells, text))
}

/// One cell from the start of `text`; returns the text after it.
fn parse_cell<'a>(text: &'a str, col: &Column) -> Option<(Cell, &'a str)> {
    if let Some(quoted) = text.strip_prefix('"') {
        let mut value = String::new();
        let mut chars = quoted.char_indices();
        while let Some((i, c)) = chars.next() {
            if c != '"' {
                value.push(c);
                continue;
            }
            if quoted[i + 1..].starts_with('"') {
                value.push('"');
                chars.next();
                continue;
            }
            let cell = if col.kind == "json" {
                serde_json::from_str(&value).map_or(Value::String(value), nested)
            } else {
                Value::String(value)
            };
            return Some((Cell::Value(cell), &quoted[i + 1..]));
        }
        return None;
    }
    if text.starts_with(CCR_PREFIX) {
        let end = text.find(">>")? + 2;
        return Some((Cell::Opaque, &text[end..]));
    }
    let end = text.find([',', '\n']).unwrap_or(text.len());
    let raw = &text[..end];
    let cell = match raw {
        "" => Cell::Missing,
        "null" => Cell::Value(Value::Null),
        _ => Cell::Value(bare(raw, &col.kind)),
    };
    Some((cell, &text[end..]))
}

/// A bare cell's value under its column type.
fn bare(raw: &str, kind: &str) -> Value {
    let parsed = || serde_json::from_str::<Value>(raw).ok();
    let typed = match kind {
        "int" | "float" => parsed().filter(Value::is_number),
        "bool" => parsed().filter(Value::is_boolean),
        "json" => parsed().map(nested),
        _ => None,
    };
    typed.unwrap_or_else(|| Value::String(raw.to_string()))
}

/// A nested `{"_compaction":"table",...}` render back to its array, and a
/// `{"_compaction":"buckets",...}` one to its buckets' rows in the order
/// written; any other value as it is.
fn nested(v: Value) -> Value {
    let Value::Object(o) = &v else { return v };
    let decoded = match o.get("_compaction").and_then(Value::as_str) {
        Some("table") => table_rows(o),
        Some("buckets") => o
            .get("_buckets")
            .and_then(Value::as_array)
            .and_then(|buckets| {
                buckets.iter().try_fold(Vec::new(), |mut all, b| {
                    all.extend(table_rows(b.as_object()?)?);
                    Some(all)
                })
            }),
        _ => None,
    };
    decoded.map_or(v, Value::Array)
}

/// The records of one nested `_schema` + `_rows` table.
fn table_rows(o: &Map<String, Value>) -> Option<Vec<Value>> {
    let names: Vec<Vec<String>> = o
        .get("_schema")?
        .as_array()?
        .iter()
        .map(|f| column_path(f.get("name")?.as_str()?))
        .collect::<Option<_>>()?;
    o.get("_rows")?
        .as_array()?
        .iter()
        .map(|row| {
            let cells = row.as_array()?;
            (cells.len() == names.len()).then_some(())?;
            let mut rec = Map::new();
            for (path, cell) in names.iter().zip(cells) {
                assign(&mut rec, path, nested(cell.clone()));
            }
            Some(Value::Object(rec))
        })
        .collect()
}

/// The record a row decodes to, with opaque cells taken from `original`.
fn record(cols: &[Column], cells: Vec<Cell>, original: &Value) -> Option<Value> {
    let mut rec = Map::new();
    for (col, cell) in cols.iter().zip(cells) {
        match cell {
            Cell::Missing => {}
            Cell::Value(v) => assign(&mut rec, &col.path, v),
            Cell::Opaque => {
                let v = col.path.iter().try_fold(original, |v, k| v.get(k))?;
                v.is_string().then_some(())?;
                assign(&mut rec, &col.path, v.clone());
            }
        }
    }
    Some(Value::Object(rec))
}

fn assign(rec: &mut Map<String, Value>, path: &[String], v: Value) {
    let Some((last, parents)) = path.split_last() else {
        return;
    };
    let mut cur = rec;
    for key in parents {
        let slot = cur
            .entry(key.clone())
            .or_insert_with(|| Value::Object(Map::new()));
        if !slot.is_object() {
            *slot = Value::Object(Map::new());
        }
        cur = slot.as_object_mut().expect("just made an object");
    }
    cur.insert(last.clone(), v);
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
        let strings = ["", "null", "a,b", "say \"hi\"", "line\nbreak"];
        let items = rows(5, |i| json!({"id": i, "s": strings[i]}));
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

    fn mixed(i: usize) -> Value {
        if i % 2 == 0 {
            json!({"kind": "a", "id": i, "alpha": i})
        } else {
            json!({"kind": "b", "id": i, "beta": format!("b{i}"), "gamma": i})
        }
    }

    #[test]
    fn buckets_round_trip_only_when_they_keep_the_order() {
        let interleaved = rows(12, mixed);
        let text = render(&interleaved);
        assert!(text.starts_with("__buckets:"), "{text}");
        assert!(!decodes_to(&text, &interleaved), "buckets regroup the rows");

        let mut grouped = interleaved.clone();
        grouped.sort_by_key(|v| v["kind"].as_str().unwrap().to_string());
        assert!(decodes_to(&render(&grouped), &grouped));
    }

    #[test]
    fn a_dotted_key_is_not_read_back_as_a_path() {
        let items = rows(5, |i| json!({"id": i, "a.b": i}));
        assert!(!decodes_to(&render(&items), &items));
    }

    #[test]
    fn a_very_deep_dotted_key_fails_without_building_it() {
        let key = format!("{}b", "a.".repeat(100_000));
        let items = vec![json!({ key.clone(): 1 })];
        assert!(!decodes_to(&format!("[1]{{{key}:int}}\n1\n"), &items));
    }

    #[test]
    fn a_nested_table_with_a_very_deep_column_fails() {
        let key = format!("{}b", "a.".repeat(100_000));
        let table = json!({"_compaction": "table", "_schema": [{"name": key}], "_rows": [[1]]});
        let cell = serde_json::to_string(&table).unwrap().replace('"', "\"\"");
        let items = vec![json!({ "j": [{ key.clone(): 1 }] })];
        assert!(!decodes_to(&format!("[1]{{j:json}}\n\"{cell}\"\n"), &items));
    }

    #[test]
    fn nested_buckets_decode_in_the_order_written() {
        let kinds = |grouped: bool| -> Vec<Value> {
            (0..12)
                .map(|i| {
                    let a = if grouped { i < 6 } else { i % 2 == 0 };
                    if a {
                        json!({"kind": "a", "id": i, "alpha": i})
                    } else {
                        json!({"kind": "b", "id": i, "beta": format!("b{i}"), "gamma": i})
                    }
                })
                .collect()
        };
        for (grouped, lossless) in [(true, true), (false, false)] {
            let items: Vec<Value> = (0..6)
                .map(|n| json!({"n": n, "rec": kinds(grouped)}))
                .collect();
            let text = render(&items);
            assert!(text.contains("buckets"), "{text}");
            assert_eq!(
                decodes_to(&text, &items),
                lossless,
                "grouped={grouped}: {text}"
            );
        }
    }

    #[test]
    fn a_different_array_fails() {
        let items = rows(5, |i| json!({"id": i}));
        let mut other = items.clone();
        other[2] = json!({"id": 99});
        assert!(!decodes_to(&render(&items), &other));
    }

    #[test]
    fn dropped_rows_fail() {
        let items = rows(5, |i| json!({"id": i}));
        let text = render(&items).replacen("[5]", "[4]", 1);
        assert!(!decodes_to(&text, &items));
    }
}
