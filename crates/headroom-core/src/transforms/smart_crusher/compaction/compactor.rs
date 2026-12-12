//! TabularCompactor — array → [`Compaction`] IR.
//!
//! # Pipeline
//!
//! ```text
//! &[Value]  →  detect uniformity  →  build schema  →  build rows
//!                    │
//!                    ├─ heterogeneous? → bucket by discriminator
//!                    │                    (Compaction::Buckets)
//!                    │
//!                    └─ homogeneous → flatten nested-uniform columns
//!                                        (Compaction::Table)
//! ```
//!
//! # Decision rules
//!
//! - **Untouched fall-through.** Items < 2, non-object items, or a key
//!   distribution too uneven for tabular form → return [`Compaction::Untouched`]
//!   so the existing lossy path takes over.
//! - **Schema = union of all keys**, in an order consistent with every
//!   row's own key order (first-seen order breaks ties), so a decoded row
//!   has its keys in the original order. When the rows disagree on order,
//!   the columns fall back to descending frequency then alphabetical,
//!   and the render is not lossless. Sparse fields keep their slot —
//!   cells in rows that lack the field render as [`CellValue::Missing`].
//! - **Heterogeneous case.** When < 50% of keys appear in >= 80% of rows,
//!   look for a discriminator (a string field present in every row whose
//!   value distribution partitions cleanly). If found, emit
//!   [`Compaction::Buckets`]; else [`Compaction::Untouched`].
//! - **Nested-uniform flatten.** A field that's an object in every row
//!   with the same inner key set, where flattening doesn't blow up the
//!   column count by more than `max_flatten_inner_keys`, gets promoted
//!   into dotted columns (`meta.region`, `meta.tier`).
//! - **Nested tables.** A column whose every present, non-null value is
//!   an array of at least two objects becomes a `table` column of
//!   [`CellValue::Nested`] sub-compactions, at most
//!   [`MAX_TABLE_NESTING`] levels deep. Any other column keeps such arrays
//!   as plain JSON. Strings stay strings, even ones that hold JSON
//!   ([`CellClass::StringifiedJson`]): a nested table decodes to an array,
//!   never back to the string.
//! - **Opaque blob.** [`CellClass::Opaque`] cells become
//!   [`CellValue::OpaqueRef`] keyed by a 12-char SHA-256 prefix.
//!
//! [`CellClass`]: super::classifier::CellClass
//! [`CellClass::StringifiedJson`]: super::classifier::CellClass::StringifiedJson
//! [`CellClass::Opaque`]: super::classifier::CellClass::Opaque

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::Value;
use sha2::{Digest, Sha256};

use super::classifier::{classify_cell, CellClass, ClassifyConfig};
use super::ir::{Bucket, CellValue, Compaction, FieldSpec, Row, Schema};
use crate::ccr::CcrStore;

/// Deepest chain of `table` cells the compactor builds. Each level
/// CSV-quotes the one inside it, doubling its quotes, so the bound keeps
/// the text from growing exponentially. Matches the decoder's bound
/// ([`super::verify::MAX_TABLE_NESTING`]).
pub const MAX_TABLE_NESTING: usize = super::verify::MAX_TABLE_NESTING;

/// Config for the compactor.
#[derive(Debug, Clone)]
pub struct CompactConfig {
    pub classify: ClassifyConfig,

    /// Minimum item count to attempt tabular compaction. Below this,
    /// return [`Compaction::Untouched`]. Default: 2.
    pub min_items: usize,

    /// A field is "core" if it appears in at least this fraction of
    /// rows. Schemas with too few core fields trigger heterogeneous
    /// (bucket) handling. Default: 0.8.
    pub core_field_fraction: f64,

    /// Heterogeneity threshold: when fewer than this fraction of all
    /// observed keys are core, treat the array as heterogeneous and
    /// look for a discriminator. Default: 0.5.
    pub heterogeneous_core_ratio: f64,

    /// Cap on inner-key count for nested-uniform flattening. Larger
    /// inner schemas stay nested rather than exploding column count.
    /// Default: 6.
    pub max_flatten_inner_keys: usize,

    /// Minimum bucket count before considering a candidate discriminator
    /// "useful". Default: 2.
    pub min_buckets: usize,

    /// Maximum bucket count — too many buckets means the discriminator
    /// is too granular (e.g. an ID column). Default: 8.
    pub max_buckets: usize,
}

impl Default for CompactConfig {
    fn default() -> Self {
        Self {
            classify: ClassifyConfig::default(),
            min_items: 2,
            core_field_fraction: 0.8,
            heterogeneous_core_ratio: 0.6,
            max_flatten_inner_keys: 6,
            min_buckets: 2,
            max_buckets: 8,
        }
    }
}

/// Top-level compaction entry point.
///
/// Opaque blobs become CCR pointers, but the original payload is **not**
/// stored — callers that need `<<ccr:...>>` markers to resolve on
/// retrieval must use [`compact_with_store`] instead.
pub fn compact(items: &[Value], cfg: &CompactConfig) -> Compaction {
    compact_inner(items, cfg, None, 0)
}

/// Like [`compact`], but stash every opaque-blob payload in `store` under
/// the same 12-char hash that ends up in its `<<ccr:HASH,...>>` marker, so
/// the runtime can serve the original back on a `headroom_retrieve` call /
/// `GET /v1/retrieve/{hash}`. Mirrors the contract already honored by the
/// opaque-string path in [`super::walker::emit_opaque_ccr_marker`].
///
/// The IR (and therefore the rendered marker text) is identical whether or
/// not a store is supplied — the store only adds a side-effecting write, so
/// `compact(items, cfg)` and `compact_with_store(items, cfg, Some(store))`
/// return the same [`Compaction`].
pub fn compact_with_store(
    items: &[Value],
    cfg: &CompactConfig,
    store: Option<&Arc<dyn CcrStore>>,
) -> Compaction {
    compact_inner(items, cfg, store, 0)
}

/// `nesting` counts the `table` cells this array sits inside.
fn compact_inner(
    items: &[Value],
    cfg: &CompactConfig,
    store: Option<&Arc<dyn CcrStore>>,
    nesting: usize,
) -> Compaction {
    if items.len() < cfg.min_items {
        return Compaction::Untouched(Value::Array(items.to_vec()));
    }
    if !items.iter().all(|v| matches!(v, Value::Object(_))) {
        return Compaction::Untouched(Value::Array(items.to_vec()));
    }

    let key_freqs = compute_key_freqs(items);
    let total = items.len();
    let core_threshold = (total as f64 * cfg.core_field_fraction).ceil() as usize;
    let core_count = key_freqs.values().filter(|&&f| f >= core_threshold).count();
    let total_keys = key_freqs.len();

    let core_ratio = if total_keys == 0 {
        1.0
    } else {
        core_count as f64 / total_keys as f64
    };

    if core_ratio < cfg.heterogeneous_core_ratio {
        if let Some(disc) = detect_discriminator(items, &key_freqs, cfg) {
            return bucket_by(items, &disc, cfg, store, nesting);
        }
        // No clean discriminator — fall through to a sparse Table
        // rather than refusing. A sparse table is still better than
        // letting the lossy path drop fields wholesale.
    }

    build_homogeneous_table(items, &key_freqs, cfg, store, nesting)
}

fn compute_key_freqs(items: &[Value]) -> BTreeMap<String, usize> {
    let mut freqs: BTreeMap<String, usize> = BTreeMap::new();
    for item in items {
        if let Value::Object(map) = item {
            for k in map.keys() {
                *freqs.entry(k.clone()).or_insert(0) += 1;
            }
        }
    }
    freqs
}

fn build_homogeneous_table(
    items: &[Value],
    key_freqs: &BTreeMap<String, usize>,
    cfg: &CompactConfig,
    store: Option<&Arc<dyn CcrStore>>,
    nesting: usize,
) -> Compaction {
    let ordered_keys = column_order(items, key_freqs);

    let total = items.len();
    let mut field_specs: Vec<FieldSpec> = ordered_keys
        .iter()
        .map(|k| FieldSpec {
            name: k.clone(),
            type_tag: infer_type_tag(items, k),
            nullable: key_freqs[k] < total
                || items
                    .iter()
                    .filter_map(|v| v.as_object())
                    .any(|o| matches!(o.get(k), Some(Value::Null))),
        })
        .collect();

    let mut rows: Vec<Row> = items
        .iter()
        .map(|item| build_row(item, &ordered_keys, cfg, store, nesting))
        .collect();

    settle_table_columns(&mut field_specs, &mut rows, items, &ordered_keys);
    flatten_uniform_nested(&mut field_specs, &mut rows, cfg);

    Compaction::Table {
        schema: Schema {
            fields: field_specs,
        },
        rows,
        original_count: items.len(),
    }
}

/// Columns in an order consistent with every row's key order, ties
/// broken by first appearance; `None` from the merge (rows disagree)
/// falls back to descending frequency, then alphabetical.
fn column_order(items: &[Value], key_freqs: &BTreeMap<String, usize>) -> Vec<String> {
    merged_key_order(items).unwrap_or_else(|| {
        let mut keys: Vec<(&String, &usize)> = key_freqs.iter().collect();
        keys.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        keys.into_iter().map(|(k, _)| k.clone()).collect()
    })
}

/// Topological merge of the rows' key sequences (Kahn's algorithm over
/// "a comes right before b in some row" edges, smallest first-seen index
/// first). `None` when the rows order some pair of keys both ways.
fn merged_key_order(items: &[Value]) -> Option<Vec<String>> {
    use std::cmp::Reverse;
    use std::collections::{BinaryHeap, HashMap, HashSet};

    let mut index: HashMap<&str, usize> = HashMap::new();
    let mut keys: Vec<&str> = Vec::new();
    let mut edges: HashSet<(usize, usize)> = HashSet::new();
    for item in items {
        let mut prev: Option<usize> = None;
        for k in item.as_object()?.keys() {
            let id = *index.entry(k.as_str()).or_insert_with(|| {
                keys.push(k.as_str());
                keys.len() - 1
            });
            if let Some(p) = prev {
                edges.insert((p, id));
            }
            prev = Some(id);
        }
    }
    let mut indegree = vec![0usize; keys.len()];
    let mut next: Vec<Vec<usize>> = vec![Vec::new(); keys.len()];
    for &(a, b) in &edges {
        indegree[b] += 1;
        next[a].push(b);
    }
    let mut ready: BinaryHeap<Reverse<usize>> = (0..keys.len())
        .filter(|&i| indegree[i] == 0)
        .map(Reverse)
        .collect();
    let mut order = Vec::with_capacity(keys.len());
    while let Some(Reverse(i)) = ready.pop() {
        order.push(keys[i].to_string());
        for &j in &next[i] {
            indegree[j] -= 1;
            if indegree[j] == 0 {
                ready.push(Reverse(j));
            }
        }
    }
    (order.len() == keys.len()).then_some(order)
}

/// A column becomes `table` when every present, non-null cell is a nested
/// sub-compaction; in any other column, nested cells go back to the plain
/// JSON array they came from, so a `json` cell never holds a render.
fn settle_table_columns(
    specs: &mut [FieldSpec],
    rows: &mut [Row],
    items: &[Value],
    ordered_keys: &[String],
) {
    for (col, spec) in specs.iter_mut().enumerate() {
        let cells = || rows.iter().filter_map(|r| r.0.get(col));
        if !cells().any(|c| matches!(c, CellValue::Nested(_))) {
            continue;
        }
        let all_nested = cells().all(|c| {
            matches!(
                c,
                CellValue::Nested(_) | CellValue::Missing | CellValue::Scalar(Value::Null)
            )
        });
        if all_nested {
            spec.type_tag = "table".into();
            continue;
        }
        let key = &ordered_keys[col];
        for (row, item) in rows.iter_mut().zip(items) {
            if let (Some(cell @ CellValue::Nested(_)), Some(v)) =
                (row.0.get_mut(col), item.get(key))
            {
                *cell = CellValue::Scalar(v.clone());
            }
        }
    }
}

fn build_row(
    item: &Value,
    ordered_keys: &[String],
    cfg: &CompactConfig,
    store: Option<&Arc<dyn CcrStore>>,
    nesting: usize,
) -> Row {
    let obj = match item.as_object() {
        Some(o) => o,
        None => return Row::new(vec![]),
    };
    let cells: Vec<CellValue> = ordered_keys
        .iter()
        .map(|k| match obj.get(k) {
            None => CellValue::Missing,
            Some(v) => cell_from_value(v, cfg, store, nesting),
        })
        .collect();
    Row::new(cells)
}

fn cell_from_value(
    v: &Value,
    cfg: &CompactConfig,
    store: Option<&Arc<dyn CcrStore>>,
    nesting: usize,
) -> CellValue {
    match classify_cell(v, &cfg.classify) {
        CellClass::Scalar => CellValue::Scalar(v.clone()),
        CellClass::JsonObject => CellValue::Scalar(v.clone()), // flatten pass may promote
        CellClass::JsonArray => {
            // Recurse if the inner array is array-of-objects; else scalar.
            if let Value::Array(items) = v {
                // A table cell keeps one key order for all its rows; rows
                // that disagree stay a literal JSON array, which does.
                if nesting < MAX_TABLE_NESTING
                    && items.len() >= cfg.min_items.max(2)
                    && items.iter().all(|i| matches!(i, Value::Object(_)))
                    && merged_key_order(items).is_some()
                {
                    return CellValue::Nested(Box::new(compact_inner(
                        items,
                        cfg,
                        store,
                        nesting + 1,
                    )));
                }
            }
            CellValue::Scalar(v.clone())
        }
        // A string stays a string, even one holding JSON. Un-escaping it
        // (into a nested table or the value it spells) would decode to
        // that value, never back to the string (#4053). The formatter
        // JSON-quotes ambiguous strings in `json` columns.
        CellClass::StringifiedJson(_) => CellValue::Scalar(v.clone()),
        CellClass::Opaque(kind) => {
            let s = match v {
                Value::String(s) => s,
                _ => return CellValue::Scalar(v.clone()),
            };
            let ccr_hash = hash_opaque(s.as_bytes());
            // Stash the original so `GET /v1/retrieve/{hash}` and the
            // `headroom_retrieve` tool can serve it back — mirrors
            // `walker::emit_opaque_ccr_marker`. Without this write the
            // marker points at a key that was never stored and retrieval
            // 404s (issue #1083).
            if let Some(store) = store {
                store.put(&ccr_hash, s);
            }
            CellValue::OpaqueRef {
                ccr_hash,
                byte_size: s.len(),
                kind,
            }
        }
    }
}

/// Promote fields whose every row holds an object with the same key
/// set into dotted columns. Bounded by `cfg.max_flatten_inner_keys` so
/// a 50-key inner schema doesn't blow up the table width.
fn flatten_uniform_nested(specs: &mut Vec<FieldSpec>, rows: &mut [Row], cfg: &CompactConfig) {
    let mut i = 0;
    while i < specs.len() {
        let inner_keys = match uniform_object_keys(specs, rows, i) {
            Some(keys) if !keys.is_empty() && keys.len() <= cfg.max_flatten_inner_keys => keys,
            _ => {
                i += 1;
                continue;
            }
        };

        let parent_name = specs[i].name.clone();
        let new_specs: Vec<FieldSpec> = inner_keys
            .iter()
            .map(|k| FieldSpec {
                name: format!("{parent_name}.{k}"),
                type_tag: "string".into(),
                nullable: false,
            })
            .collect();
        let n_new = new_specs.len();

        // Splice into specs: replace specs[i] with new_specs.
        specs.splice(i..i + 1, new_specs);

        // Rewrite each row: replace row.0[i] with N expanded cells.
        for row in rows.iter_mut() {
            let original = row.0.remove(i);
            let inner_obj: Option<serde_json::Map<String, Value>> = match original {
                CellValue::Scalar(Value::Object(map)) => Some(map),
                CellValue::Missing => None,
                _ => unreachable!(
                    "uniform_object_keys guarantees every cell is Scalar(Object) or Missing"
                ),
            };
            let expanded: Vec<CellValue> = inner_keys
                .iter()
                .map(|k| match &inner_obj {
                    None => CellValue::Missing,
                    Some(map) => match map.get(k) {
                        None => CellValue::Missing,
                        Some(v) => CellValue::Scalar(v.clone()),
                    },
                })
                .collect();
            for (offset, cell) in expanded.into_iter().enumerate() {
                row.0.insert(i + offset, cell);
            }
        }

        // Refine type tags + nullability from data.
        for offset in 0..n_new {
            let col_idx = i + offset;
            let mut nullable = false;
            let inferred = infer_type_tag_from_cells(rows, col_idx, &mut nullable);
            specs[col_idx].type_tag = inferred;
            specs[col_idx].nullable = nullable;
        }

        i += n_new;
    }
}

fn infer_type_tag_from_cells(rows: &[Row], col: usize, nullable: &mut bool) -> String {
    let mut tag = "string";
    let mut saw_value = false;
    for row in rows {
        if let Some(cell) = row.0.get(col) {
            match cell {
                CellValue::Missing => *nullable = true,
                CellValue::Scalar(Value::Null) => *nullable = true,
                CellValue::Scalar(v) => {
                    if !saw_value {
                        tag = type_tag_for(v);
                        saw_value = true;
                    } else if type_tag_for(v) != tag {
                        tag = "json";
                    }
                }
                _ => tag = "json",
            }
        }
    }
    tag.to_string()
}

/// Returns Some(inner_keys) if every row's cell at `col` is an object
/// with the same key set (or Missing). None otherwise.
fn uniform_object_keys(specs: &[FieldSpec], rows: &[Row], col: usize) -> Option<Vec<String>> {
    if specs[col].name.contains('.') {
        // Already a flattened column.
        return None;
    }
    let mut canonical: Option<Vec<String>> = None;
    let mut saw_object = false;
    for row in rows {
        let cell = row.0.get(col)?;
        match cell {
            CellValue::Missing => continue,
            CellValue::Scalar(Value::Object(map)) => {
                let keys: Vec<String> = map.keys().cloned().collect();
                saw_object = true;
                match &canonical {
                    None => canonical = Some(keys),
                    Some(existing) => {
                        if existing != &keys {
                            return None;
                        }
                    }
                }
            }
            _ => return None,
        }
    }
    if !saw_object {
        return None;
    }
    canonical
}

fn infer_type_tag(items: &[Value], key: &str) -> String {
    let mut tag: Option<&'static str> = None;
    for it in items {
        if let Some(v) = it.as_object().and_then(|m| m.get(key)) {
            if matches!(v, Value::Null) {
                continue;
            }
            let t = type_tag_for(v);
            match tag {
                None => tag = Some(t),
                Some(existing) if existing != t => {
                    tag = Some("json");
                    break;
                }
                _ => {}
            }
        }
    }
    tag.unwrap_or("string").to_string()
}

fn type_tag_for(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_i64() || n.is_u64() => "int",
        Value::Number(_) => "float",
        Value::String(_) => "string",
        Value::Object(_) | Value::Array(_) => "json",
    }
}

fn hash_opaque(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    let digest = h.finalize();
    // 12-char hex prefix — collision-resistant enough for a single
    // payload in flight, short enough to keep the marker compact.
    let hex: String = digest.iter().take(6).map(|b| format!("{b:02x}")).collect();
    hex
}

// ─────────────────────────── heterogeneous bucketing ───────────────────────────

/// Find a discriminator field — string-typed, present in every row,
/// with a value distribution that partitions cleanly into 2..=max_buckets
/// non-trivial buckets.
fn detect_discriminator(
    items: &[Value],
    key_freqs: &BTreeMap<String, usize>,
    cfg: &CompactConfig,
) -> Option<String> {
    let total = items.len();
    let mut best: Option<(String, usize)> = None; // (key, bucket_count)

    for (k, &freq) in key_freqs {
        if freq < total {
            continue; // must be present in every row
        }
        // Collect values; require all strings.
        let mut values: Vec<&str> = Vec::with_capacity(total);
        let mut all_strings = true;
        for item in items {
            match item.as_object().and_then(|m| m.get(k)) {
                Some(Value::String(s)) => values.push(s.as_str()),
                _ => {
                    all_strings = false;
                    break;
                }
            }
        }
        if !all_strings {
            continue;
        }
        let mut distinct: std::collections::HashSet<&str> = std::collections::HashSet::new();
        for v in &values {
            distinct.insert(*v);
        }
        let n = distinct.len();
        if n < cfg.min_buckets || n > cfg.max_buckets {
            continue;
        }
        // Reject discriminators that are essentially unique (1 row per
        // bucket — that's an ID, not a category).
        if n as f64 / total as f64 > 0.7 {
            continue;
        }
        let score = n; // prefer more buckets up to max
        match &best {
            None => best = Some((k.clone(), score)),
            Some((_, s)) if score > *s => best = Some((k.clone(), score)),
            _ => {}
        }
    }
    best.map(|(k, _)| k)
}

fn bucket_by(
    items: &[Value],
    discriminator: &str,
    cfg: &CompactConfig,
    store: Option<&Arc<dyn CcrStore>>,
    nesting: usize,
) -> Compaction {
    // Buckets are written in key order; `order` records where each input
    // row went so the decoder can interleave them back.
    let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, item) in items.iter().enumerate() {
        let key = item
            .get(discriminator)
            .and_then(Value::as_str)
            .unwrap_or("__missing__")
            .to_string();
        groups.entry(key).or_default().push(i);
    }
    let mut order = vec![0usize; items.len()];
    let buckets: Vec<Bucket> = groups
        .into_iter()
        .enumerate()
        .map(|(b, (key, members))| {
            for &i in &members {
                order[i] = b;
            }
            let group_items: Vec<Value> = members.iter().map(|&i| items[i].clone()).collect();
            // Always a table, even for one row: a bucket must decode to
            // its rows, so it cannot fall back to anything else.
            let freqs = compute_key_freqs(&group_items);
            match build_homogeneous_table(&group_items, &freqs, cfg, store, nesting) {
                Compaction::Table { schema, rows, .. } => Bucket {
                    key: Value::String(key),
                    schema,
                    rows,
                },
                _ => unreachable!("build_homogeneous_table always returns a Table"),
            }
        })
        .collect();
    Compaction::Buckets {
        discriminator: discriminator.to_string(),
        buckets,
        original_count: items.len(),
        order,
    }
}

#[cfg(test)]
mod tests {
    use super::super::ir::OpaqueKind;
    use super::*;
    use serde_json::json;

    #[test]
    fn stringified_container_strings_keep_their_identity() {
        // A string whose text is a JSON container must not render identically to
        // the container itself: the csv-schema decoder cannot tell them apart
        // afterwards (remainder of #4053, which covered scalar-looking strings).
        use super::super::formatter::{CsvSchemaFormatter, Formatter};

        let items = vec![
            json!({"id": 0, "v": []}),
            json!({"id": 1, "v": "[]"}),
            json!({"id": 2, "v": [1, 2]}),
            json!({"id": 3, "v": "[1,2]"}),
            json!({"id": 4, "v": {}}),
            json!({"id": 5, "v": "{}"}),
        ];
        let formatted = CsvSchemaFormatter::new().format(&compact(&items, &cfg()));
        let cells: Vec<&str> = formatted
            .lines()
            .skip(1)
            .map(|row| row.split_once(',').map(|(_, cell)| cell).unwrap_or(row))
            .collect();
        assert_eq!(cells.len(), 6, "unexpected table:\n{formatted}");
        // Real values stay as their CSV-quoted JSON; the string is a JSON string literal
        // (then CSV-quoted), which the decoder maps back to the string.
        assert_eq!(cells[0], "\"[]\"");
        assert_eq!(cells[1], "\"\"\"[]\"\"\"");
        assert_eq!(cells[2], "\"[1,2]\"");
        assert_eq!(cells[3], "\"\"\"[1,2]\"\"\"");
        assert_eq!(cells[4], "\"{}\"");
        assert_eq!(cells[5], "\"\"\"{}\"\"\"");
    }

    fn cfg() -> CompactConfig {
        CompactConfig::default()
    }

    #[test]
    fn empty_or_single_is_untouched() {
        let items: Vec<Value> = vec![];
        assert!(matches!(compact(&items, &cfg()), Compaction::Untouched(_)));
        let items = vec![json!({"a": 1})];
        assert!(matches!(compact(&items, &cfg()), Compaction::Untouched(_)));
    }

    #[test]
    fn non_object_array_is_untouched() {
        let items = vec![json!(1), json!(2), json!(3)];
        assert!(matches!(compact(&items, &cfg()), Compaction::Untouched(_)));
    }

    #[test]
    fn pure_tabular_produces_table() {
        let items = vec![
            json!({"id": 1, "name": "alice", "status": "ok"}),
            json!({"id": 2, "name": "bob", "status": "ok"}),
            json!({"id": 3, "name": "carol", "status": "fail"}),
        ];
        match compact(&items, &cfg()) {
            Compaction::Table {
                schema,
                rows,
                original_count,
            } => {
                assert_eq!(original_count, 3);
                assert_eq!(rows.len(), 3);
                let names = schema.field_names();
                assert!(names.contains(&"id"));
                assert!(names.contains(&"name"));
                assert!(names.contains(&"status"));
                // Type inference
                let id_spec = schema.fields.iter().find(|f| f.name == "id").unwrap();
                assert_eq!(id_spec.type_tag, "int");
            }
            other => panic!("expected Table, got {other:?}"),
        }
    }

    #[test]
    fn nested_uniform_is_flattened() {
        let items = vec![
            json!({"id": 1, "meta": {"region": "us", "tier": "gold"}}),
            json!({"id": 2, "meta": {"region": "eu", "tier": "silver"}}),
            json!({"id": 3, "meta": {"region": "us", "tier": "bronze"}}),
        ];
        match compact(&items, &cfg()) {
            Compaction::Table { schema, rows, .. } => {
                let names = schema.field_names();
                assert!(names.contains(&"meta.region"), "got {names:?}");
                assert!(names.contains(&"meta.tier"), "got {names:?}");
                assert!(!names.contains(&"meta"));
                assert_eq!(rows[0].len(), schema.fields.len());
            }
            other => panic!("expected Table, got {other:?}"),
        }
    }

    #[test]
    fn nested_mixed_keys_stay_nested() {
        let items = vec![
            json!({"id": 1, "meta": {"region": "us"}}),
            json!({"id": 2, "meta": {"region": "eu", "tier": "silver"}}),
            json!({"id": 3, "meta": {"tier": "bronze"}}),
        ];
        match compact(&items, &cfg()) {
            Compaction::Table { schema, .. } => {
                let names = schema.field_names();
                // No flatten — all-different key sets per row
                assert!(names.contains(&"meta"));
                assert!(!names.iter().any(|n| n.starts_with("meta.")));
            }
            other => panic!("expected Table, got {other:?}"),
        }
    }

    #[test]
    fn stringified_json_stays_a_string() {
        // A nested table decodes to an array, never back to the string
        // that held it, so stringified JSON is kept as a string cell.
        let items = vec![
            json!({"event": "batch", "payload": r#"[{"x":1},{"x":2},{"x":3}]"#}),
            json!({"event": "batch", "payload": r#"[{"x":4},{"x":5}]"#}),
        ];
        match compact(&items, &cfg()) {
            Compaction::Table { rows, .. } => {
                assert!(matches!(&rows[0].0[1], CellValue::Scalar(Value::String(_))));
            }
            other => panic!("expected Table, got {other:?}"),
        }
    }

    #[test]
    fn arrays_of_objects_become_a_table_column() {
        let items = vec![
            json!({"id": 1, "rec": [{"x": 1}, {"x": 2}]}),
            json!({"id": 2, "rec": null}),
            json!({"id": 3, "rec": [{"x": 3}, {"x": 4}]}),
        ];
        match compact(&items, &cfg()) {
            Compaction::Table { schema, rows, .. } => {
                assert_eq!(schema.fields[1].type_tag, "table");
                assert!(matches!(&rows[0].0[1], CellValue::Nested(_)));
            }
            other => panic!("expected Table, got {other:?}"),
        }
    }

    #[test]
    fn a_column_mixing_tables_and_other_arrays_stays_json() {
        let items = vec![
            json!({"id": 1, "rec": [{"x": 1}, {"x": 2}]}),
            json!({"id": 2, "rec": [{"x": 3}]}),
        ];
        match compact(&items, &cfg()) {
            Compaction::Table { schema, rows, .. } => {
                assert_eq!(schema.fields[1].type_tag, "json");
                assert!(matches!(&rows[0].0[1], CellValue::Scalar(Value::Array(_))));
            }
            other => panic!("expected Table, got {other:?}"),
        }
    }

    #[test]
    fn nested_rows_that_disagree_on_key_order_stay_json() {
        let rec: Value = serde_json::from_str(r#"[{"b":1,"c":2},{"c":3,"b":4}]"#).unwrap();
        let items = vec![
            json!({"id": 1, "rec": rec.clone()}),
            json!({"id": 2, "rec": rec}),
        ];
        match compact(&items, &cfg()) {
            Compaction::Table { schema, .. } => assert_eq!(schema.fields[1].type_tag, "json"),
            other => panic!("expected Table, got {other:?}"),
        }
    }

    #[test]
    fn table_nesting_is_bounded() {
        let mut v = json!([{"leaf": 1}, {"leaf": 2}]);
        for _ in 0..6 {
            v = json!([{"inner": v.clone()}, {"inner": v}]);
        }
        let c = compact(v.as_array().unwrap(), &cfg());
        fn depth(c: &Compaction) -> usize {
            match c {
                Compaction::Table { rows, .. } => rows
                    .iter()
                    .flat_map(|r| r.0.iter())
                    .map(|cell| match cell {
                        CellValue::Nested(sub) => 1 + depth(sub),
                        _ => 0,
                    })
                    .max()
                    .unwrap_or(0),
                _ => 0,
            }
        }
        assert_eq!(depth(&c), MAX_TABLE_NESTING);
    }

    #[test]
    fn opaque_cell_becomes_ccr_ref() {
        let big = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=".repeat(8);
        let items = vec![
            json!({"id": 1, "blob": big.clone()}),
            json!({"id": 2, "blob": big.clone()}),
        ];
        match compact(&items, &cfg()) {
            Compaction::Table { rows, schema, .. } => {
                let blob_idx = schema
                    .fields
                    .iter()
                    .position(|f| f.name == "blob")
                    .expect("blob col");
                match &rows[0].0[blob_idx] {
                    CellValue::OpaqueRef {
                        ccr_hash,
                        byte_size,
                        kind,
                    } => {
                        assert!(!ccr_hash.is_empty());
                        assert_eq!(*byte_size, big.len());
                        assert_eq!(*kind, OpaqueKind::Base64Blob);
                    }
                    other => panic!("expected OpaqueRef, got {other:?}"),
                }
            }
            other => panic!("expected Table, got {other:?}"),
        }
    }

    #[test]
    fn heterogeneous_array_buckets_by_discriminator() {
        let items = vec![
            json!({"type": "user", "id": 1, "name": "alice"}),
            json!({"type": "user", "id": 2, "name": "bob"}),
            json!({"type": "order", "id": 99, "total": 50}),
            json!({"type": "order", "id": 100, "total": 75}),
        ];
        match compact(&items, &cfg()) {
            Compaction::Buckets {
                discriminator,
                buckets,
                original_count,
                order,
            } => {
                assert_eq!(discriminator, "type");
                assert_eq!(buckets.len(), 2);
                assert_eq!(original_count, 4);
                // Buckets are written in key order: "order" then "user".
                assert_eq!(order, vec![1, 1, 0, 0]);
                let total_rows: usize = buckets.iter().map(|b| b.rows.len()).sum();
                assert_eq!(total_rows, 4);
            }
            other => panic!("expected Buckets, got {other:?}"),
        }
    }

    #[test]
    fn id_like_field_not_chosen_as_discriminator() {
        // Every "id" is unique → reject as discriminator.
        let items = vec![
            json!({"id": "a1", "kind": "x"}),
            json!({"id": "a2", "kind": "x"}),
            json!({"id": "a3", "kind": "y"}),
            json!({"id": "a4", "kind": "y"}),
        ];
        // Schema is well-defined (homogeneous) so we won't even enter
        // the discriminator path. But verify directly.
        let mut freqs = BTreeMap::new();
        freqs.insert("id".to_string(), 4);
        freqs.insert("kind".to_string(), 4);
        let disc = detect_discriminator(&items, &freqs, &cfg());
        assert_eq!(disc.as_deref(), Some("kind"));
    }

    #[test]
    fn columns_follow_the_rows_key_order() {
        // First-seen order, consistent with every row.
        let items: Vec<Value> = [
            r#"{"common":1,"z_rare":1}"#,
            r#"{"common":2,"a_rare":1}"#,
            r#"{"common":3}"#,
        ]
        .iter()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
        match compact(&items, &cfg()) {
            Compaction::Table { schema, .. } => {
                assert_eq!(schema.field_names(), vec!["common", "z_rare", "a_rare"]);
            }
            other => panic!("got {other:?}"),
        }
    }

    #[test]
    fn rows_that_disagree_on_key_order_fall_back_to_frequency_order() {
        let items: Vec<Value> = [r#"{"b":1,"a":1,"c":1}"#, r#"{"a":2,"b":2}"#]
            .iter()
            .map(|s| serde_json::from_str(s).unwrap())
            .collect();
        match compact(&items, &cfg()) {
            Compaction::Table { schema, .. } => {
                assert_eq!(schema.field_names(), vec!["a", "b", "c"]);
            }
            other => panic!("got {other:?}"),
        }
    }

    #[test]
    fn nullable_field_marked() {
        let items = vec![
            json!({"id": 1, "tag": "a"}),
            json!({"id": 2}),
            json!({"id": 3, "tag": null}),
        ];
        match compact(&items, &cfg()) {
            Compaction::Table { schema, .. } => {
                let tag = schema.fields.iter().find(|f| f.name == "tag").unwrap();
                assert!(tag.nullable);
                let id = schema.fields.iter().find(|f| f.name == "id").unwrap();
                assert!(!id.nullable);
            }
            other => panic!("got {other:?}"),
        }
    }

    #[test]
    fn hash_opaque_stable_and_short() {
        let h1 = hash_opaque(b"hello world");
        let h2 = hash_opaque(b"hello world");
        let h3 = hash_opaque(b"different");
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
        assert_eq!(h1.len(), 12);
    }

    #[test]
    fn opaque_payload_is_stored_under_marker_hash() {
        use crate::ccr::{CcrStore, InMemoryCcrStore};
        use std::sync::Arc;

        // Same blob the `opaque_cell_becomes_ccr_ref` test uses — known to
        // classify as Opaque, so the OpaqueRef / `<<ccr:HASH,...>>` path runs.
        let big = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=".repeat(8);
        let items = vec![
            json!({"id": 1, "blob": big.clone()}),
            json!({"id": 2, "blob": big.clone()}),
        ];

        let store: Arc<dyn CcrStore> = Arc::new(InMemoryCcrStore::new());
        let c = compact_with_store(&items, &cfg(), Some(&store));

        // Pull the hash the rendered marker will carry out of the IR.
        let hash = match &c {
            Compaction::Table { rows, schema, .. } => {
                let blob_idx = schema
                    .fields
                    .iter()
                    .position(|f| f.name == "blob")
                    .expect("blob col");
                match &rows[0].0[blob_idx] {
                    CellValue::OpaqueRef { ccr_hash, .. } => ccr_hash.clone(),
                    other => panic!("expected OpaqueRef, got {other:?}"),
                }
            }
            other => panic!("expected Table, got {other:?}"),
        };

        // Issue #1083: the original payload must be retrievable under the
        // exact hash the marker carries (before the fix the store was empty).
        assert_eq!(store.get(&hash).as_deref(), Some(big.as_str()));
        // Lock the key<->marker contract: stored key == hash_opaque(payload).
        assert_eq!(hash, hash_opaque(big.as_bytes()));
    }

    #[test]
    fn store_presence_does_not_change_the_ir() {
        use crate::ccr::{CcrStore, InMemoryCcrStore};
        use std::sync::Arc;

        let big = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=".repeat(8);
        let items = vec![
            json!({"id": 1, "blob": big.clone()}),
            json!({"id": 2, "blob": big.clone()}),
        ];

        let without = compact(&items, &cfg());
        let store: Arc<dyn CcrStore> = Arc::new(InMemoryCcrStore::new());
        let with = compact_with_store(&items, &cfg(), Some(&store));

        // Marker text is store-independent — only a side-effecting write is
        // added, so the two IRs render identically. Compare a deterministic
        // formatter's output rather than Debug formatting, which is not a
        // stable contract.
        use super::super::{Formatter, JsonFormatter};
        let fmt = JsonFormatter::new();
        assert_eq!(fmt.format(&without), fmt.format(&with));
        // ...and that write actually happened.
        assert!(!store.is_empty());
    }
}
