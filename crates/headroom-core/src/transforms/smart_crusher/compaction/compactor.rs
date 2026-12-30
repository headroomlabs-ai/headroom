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

use std::collections::{BTreeMap, HashMap};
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

/// Hard cap on the column count of a table built from untrusted input.
/// A wider key union returns [`Compaction::Untouched`] before any schema
/// or row is built.
pub const MAX_COLUMNS: usize = 1024;

/// Hard cap on the `rows × columns` cells all tables in one compaction
/// tree may declare in total (top-level, each bucket, each nested `table`
/// cell, and columns added by flattening). A table that would exceed it
/// is left [`Compaction::Untouched`] (or a nested cell stays a JSON
/// array), so a key-rich row followed by empty objects — or many nested
/// tables — cannot multiply into a huge matrix.
pub const MAX_CELLS: usize = 250_000;

/// Shared declared-shape budget for one compaction tree. Every table
/// reserves its `rows × columns` cells before any schema or row is built,
/// so nested tables and buckets draw from the same pool as the table that
/// contains them.
struct TableBudget {
    cells_left: usize,
}

impl TableBudget {
    fn new() -> Self {
        Self {
            cells_left: MAX_CELLS,
        }
    }

    /// Reserve `cells` declared cells, returning `false` (leaving the
    /// budget untouched) when the aggregate [`MAX_CELLS`] would be exceeded.
    fn reserve(&mut self, cells: usize) -> bool {
        if cells > self.cells_left {
            return false;
        }
        self.cells_left -= cells;
        true
    }
}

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
    let mut budget = TableBudget::new();
    compact_inner(items, cfg, None, 0, &mut budget)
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
    let mut budget = TableBudget::new();
    compact_inner(items, cfg, store, 0, &mut budget)
}

/// `nesting` counts the `table` cells this array sits inside; `budget`
/// is shared with every table, bucket and nested table in this tree.
fn compact_inner(
    items: &[Value],
    cfg: &CompactConfig,
    store: Option<&Arc<dyn CcrStore>>,
    nesting: usize,
    budget: &mut TableBudget,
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
            if let Some(bucketed) = bucket_by(items, &disc, cfg, store, nesting, budget) {
                return bucketed;
            }
        }
        // No clean discriminator — fall through to a sparse Table
        // rather than refusing. A sparse table is still better than
        // letting the lossy path drop fields wholesale.
    }

    build_homogeneous_table(items, &key_freqs, cfg, store, nesting, budget)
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

/// True when a column name splits on `.` into an empty path segment
/// (including a wholly empty name). Decoders still read such names from
/// older renders for compatibility, but new tables must not author them.
fn has_empty_path_segment(name: &str) -> bool {
    name.split('.').any(str::is_empty)
}

fn build_homogeneous_table(
    items: &[Value],
    key_freqs: &BTreeMap<String, usize>,
    cfg: &CompactConfig,
    store: Option<&Arc<dyn CcrStore>>,
    nesting: usize,
    budget: &mut TableBudget,
) -> Compaction {
    let ordered_keys = column_order(items, key_freqs);
    // Empty-segment names are legacy-read only: the compactor declines
    // before rendering a new table with them (`:int`, `meta.:int`).
    if ordered_keys.iter().any(|k| has_empty_path_segment(k)) {
        return Compaction::Untouched(Value::Array(items.to_vec()));
    }
    // Budget the declared shape before building any schema or row: one
    // key-rich row followed by empty objects must not expand into a dense
    // rows x columns matrix, and nested/bucketed tables share one pool.
    let cells = items.len().saturating_mul(ordered_keys.len());
    if ordered_keys.len() > MAX_COLUMNS || !budget.reserve(cells) {
        return Compaction::Untouched(Value::Array(items.to_vec()));
    }
    let col_index: HashMap<&str, usize> = ordered_keys
        .iter()
        .enumerate()
        .map(|(i, k)| (k.as_str(), i))
        .collect();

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
        .map(|item| build_row(item, &col_index, cfg, store, nesting, budget))
        .collect();

    settle_table_columns(&mut field_specs, &mut rows, items, &ordered_keys);
    flatten_uniform_nested(&mut field_specs, &mut rows, cfg, budget);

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
        let has_nested = rows
            .iter()
            .any(|r| matches!(r.get(col), Some(CellValue::Nested(_))));
        if !has_nested {
            continue;
        }
        // An absent column is `Missing`, which (like `Scalar(Null)`) does
        // not stop a column from being a nested table.
        let all_nested = rows.iter().all(|r| {
            matches!(
                r.get(col),
                None | Some(CellValue::Nested(_)) | Some(CellValue::Scalar(Value::Null))
            )
        });
        if all_nested {
            spec.type_tag = "table".into();
            continue;
        }
        let key = &ordered_keys[col];
        for (row, item) in rows.iter_mut().zip(items) {
            if let Some(v) = item.get(key) {
                if let Some(cell) = row.get_mut(col) {
                    if matches!(&*cell, CellValue::Nested(_)) {
                        *cell = CellValue::Scalar(v.clone());
                    }
                }
            }
        }
    }
}

fn build_row(
    item: &Value,
    col_index: &HashMap<&str, usize>,
    cfg: &CompactConfig,
    store: Option<&Arc<dyn CcrStore>>,
    nesting: usize,
    budget: &mut TableBudget,
) -> Row {
    let Some(obj) = item.as_object() else {
        return Row::default();
    };
    // Store only the keys this row actually has; absent columns stay
    // absent instead of materialising `CellValue::Missing` for each one.
    let cells: Vec<(usize, CellValue)> = obj
        .iter()
        .filter_map(|(k, v)| {
            let col = *col_index.get(k.as_str())?;
            Some((col, cell_from_value(v, cfg, store, nesting, budget)))
        })
        .collect();
    Row::from_sparse(cells)
}

fn cell_from_value(
    v: &Value,
    cfg: &CompactConfig,
    store: Option<&Arc<dyn CcrStore>>,
    nesting: usize,
    budget: &mut TableBudget,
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
                    let nested = compact_inner(items, cfg, store, nesting + 1, budget);
                    if nested.was_compacted() {
                        return CellValue::Nested(Box::new(nested));
                    }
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
/// a 50-key inner schema doesn't blow up the table width, and by the
/// table's `MAX_COLUMNS` and the shared cell budget so flattening cannot
/// push the table (or tree) past its declared-shape bounds.
fn flatten_uniform_nested(
    specs: &mut Vec<FieldSpec>,
    rows: &mut [Row],
    cfg: &CompactConfig,
    budget: &mut TableBudget,
) {
    let mut i = 0;
    while i < specs.len() {
        let inner_keys = match uniform_object_keys(specs, rows, i) {
            Some(keys) if !keys.is_empty() && keys.len() <= cfg.max_flatten_inner_keys => keys,
            _ => {
                i += 1;
                continue;
            }
        };

        // Flattening an empty inner key would author `parent.` (an empty
        // path segment); skip flattening and keep the object as JSON.
        if inner_keys.iter().any(|k| has_empty_path_segment(k)) {
            i += 1;
            continue;
        }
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
        // Flattening replaces one column with `n_new`: check the resulting
        // width and charge the added declared cells to the shared budget.
        // A column that would not fit stays a JSON cell.
        let projected_columns = specs.len() - 1 + n_new;
        let extra_cells = rows.len().saturating_mul(n_new - 1);
        if projected_columns > MAX_COLUMNS || !budget.reserve(extra_cells) {
            i += 1;
            continue;
        }

        // Splice into specs: replace specs[i] with new_specs.
        specs.splice(i..i + 1, new_specs);

        // Rewrite each row: replace the cell at column i with the n_new
        // expanded cells, shifting the columns after it. Sparse rows store
        // only present cells, so a missing parent or inner key stays absent
        // instead of filling a `Missing` slot.
        for row in rows.iter_mut() {
            let original = row.remove(i);
            for (column, _) in row.0.iter_mut() {
                if *column > i {
                    *column = *column - 1 + n_new;
                }
            }
            match original {
                None | Some(CellValue::Missing) => {}
                Some(CellValue::Scalar(Value::Object(map))) => {
                    for (offset, k) in inner_keys.iter().enumerate() {
                        if let Some(v) = map.get(k) {
                            row.0.push((i + offset, CellValue::Scalar(v.clone())));
                        }
                    }
                }
                Some(_) => unreachable!(
                    "uniform_object_keys guarantees every present cell is Scalar(Object)"
                ),
            }
            row.0.sort_by_key(|(column, _)| *column);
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
        match row.get(col) {
            None | Some(CellValue::Missing) => *nullable = true,
            Some(CellValue::Scalar(Value::Null)) => *nullable = true,
            Some(CellValue::Scalar(v)) => {
                if !saw_value {
                    tag = type_tag_for(v);
                    saw_value = true;
                } else if type_tag_for(v) != tag {
                    tag = "json";
                }
            }
            Some(_) => tag = "json",
        }
    }
    tag.to_string()
}

/// Returns Some(inner_keys) if every row's cell at `col` is an object
/// with the same key set (or Missing/absent). None otherwise.
fn uniform_object_keys(specs: &[FieldSpec], rows: &[Row], col: usize) -> Option<Vec<String>> {
    if specs[col].name.contains('.') {
        // Already a flattened column.
        return None;
    }
    let mut canonical: Option<Vec<String>> = None;
    let mut saw_object = false;
    for row in rows {
        match row.get(col) {
            None | Some(CellValue::Missing) => continue,
            Some(CellValue::Scalar(Value::Object(map))) => {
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
            Some(_) => return None,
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
    budget: &mut TableBudget,
) -> Option<Compaction> {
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
    // Declining bucketing must give back every cell its buckets (and
    // their nested tables) reserved, so the caller's fallback table gets
    // the full remaining budget.
    let saved_cells = budget.cells_left;
    let mut order = vec![0usize; items.len()];
    let mut buckets = Vec::with_capacity(groups.len());
    for (b, (key, members)) in groups.into_iter().enumerate() {
        for &i in &members {
            order[i] = b;
        }
        let group_items: Vec<Value> = members.iter().map(|&i| items[i].clone()).collect();
        // Always a table, even for one row: a bucket must decode to
        // its rows, so it cannot fall back to anything else. If a bucket
        // exceeds the table or shared budgets, decline the whole bucketing.
        let freqs = compute_key_freqs(&group_items);
        match build_homogeneous_table(&group_items, &freqs, cfg, store, nesting, budget) {
            Compaction::Table { schema, rows, .. } => buckets.push(Bucket {
                key: Value::String(key),
                schema,
                rows,
            }),
            _ => {
                budget.cells_left = saved_cells;
                return None;
            }
        }
    }
    Some(Compaction::Buckets {
        discriminator: discriminator.to_string(),
        buckets,
        original_count: items.len(),
        order,
    })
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
                assert!(matches!(
                    rows[0].get(1),
                    Some(CellValue::Scalar(Value::String(_)))
                ));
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
                assert!(matches!(rows[0].get(1), Some(CellValue::Nested(_))));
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
                assert!(matches!(
                    rows[0].get(1),
                    Some(CellValue::Scalar(Value::Array(_)))
                ));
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
                    .flat_map(|r| r.0.iter().map(|(_, cell)| cell))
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
                match rows[0].get(blob_idx) {
                    Some(CellValue::OpaqueRef {
                        ccr_hash,
                        byte_size,
                        kind,
                    }) => {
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
                match rows[0].get(blob_idx) {
                    Some(CellValue::OpaqueRef { ccr_hash, .. }) => ccr_hash.clone(),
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
    fn oversized_sparse_tables_are_untouched() {
        // A key-rich row followed by empty ones used to expand to a dense
        // rows x columns matrix before any budget check. Both the column
        // cap and the row x column cell budget must decline instead.
        let wide: serde_json::Map<String, Value> = (0..=MAX_COLUMNS)
            .map(|i| (format!("k{i}"), json!(i)))
            .collect();
        let items = vec![Value::Object(wide), json!({})];
        assert!(
            matches!(compact(&items, &cfg()), Compaction::Untouched(_)),
            "columns over MAX_COLUMNS must stay untouched"
        );

        let cols = 500usize;
        let rows = (MAX_CELLS / cols) + 2; // > MAX_CELLS cells, <= MAX_COLUMNS columns
        let wide: serde_json::Map<String, Value> =
            (0..cols).map(|i| (format!("k{i}"), json!(i))).collect();
        let mut items = vec![Value::Object(wide)];
        items.extend(std::iter::repeat_with(|| json!({})).take(rows - 1));
        assert!(
            matches!(compact(&items, &cfg()), Compaction::Untouched(_)),
            "rows x columns over MAX_CELLS must stay untouched"
        );
    }

    #[test]
    fn sparse_rows_store_only_present_cells() {
        let items = vec![
            json!({"id": 1, "note": "a"}),
            json!({"id": 2}),
            json!({"id": 3, "note": "c"}),
        ];
        match compact(&items, &cfg()) {
            Compaction::Table { schema, rows, .. } => {
                assert_eq!(schema.field_names(), vec!["id", "note"]);
                assert_eq!(rows[0].len(), 2);
                assert_eq!(rows[1].len(), 1, "missing note must not be stored");
                assert!(rows[1].get(1).is_none());
                assert!(matches!(
                    rows[1].get(0),
                    Some(CellValue::Scalar(Value::Number(_)))
                ));
            }
            other => panic!("expected Table, got {other:?}"),
        }
    }

    /// Declared cells across a compaction tree (buckets and nested tables
    /// included).
    fn declared_cells(c: &Compaction) -> usize {
        match c {
            Compaction::Table { schema, rows, .. } => table_declared_cells(schema, rows),
            Compaction::Buckets { buckets, .. } => buckets
                .iter()
                .map(|b| table_declared_cells(&b.schema, &b.rows))
                .sum(),
            Compaction::OpaqueRef { .. } | Compaction::Untouched(_) => 0,
        }
    }

    fn table_declared_cells(schema: &Schema, rows: &[Row]) -> usize {
        rows.len() * schema.fields.len()
            + rows
                .iter()
                .flat_map(|row| row.0.iter().map(|(_, cell)| cell))
                .map(|cell| match cell {
                    CellValue::Nested(sub) => declared_cells(sub),
                    _ => 0,
                })
                .sum::<usize>()
    }

    fn nested_table_count(c: &Compaction) -> usize {
        let count = |cell: &CellValue| match cell {
            CellValue::Nested(sub) => 1 + nested_table_count(sub),
            _ => 0,
        };
        match c {
            Compaction::Table { rows, .. } => rows
                .iter()
                .flat_map(|row| row.0.iter().map(|(_, cell)| cell))
                .map(count)
                .sum(),
            Compaction::Buckets { buckets, .. } => buckets
                .iter()
                .flat_map(|b| b.rows.iter())
                .flat_map(|row| row.0.iter().map(|(_, cell)| cell))
                .map(count)
                .sum(),
            Compaction::OpaqueRef { .. } | Compaction::Untouched(_) => 0,
        }
    }

    #[test]
    fn new_tables_never_author_empty_path_segments() {
        // Legacy decoders read `:int` / `meta.:int`, but the compactor
        // declines newly authored tables with empty-segment column names.
        let empty_key: Vec<Value> = (0..40).map(|_| json!({"": 1})).collect();
        assert!(matches!(
            compact(&empty_key, &cfg()),
            Compaction::Untouched(_)
        ));
        let nested_empty: Vec<Value> = (0..40).map(|_| json!({"meta": {"": 1}})).collect();
        match compact(&nested_empty, &cfg()) {
            Compaction::Table { schema, .. } => {
                assert_eq!(schema.field_names(), vec!["meta"]);
            }
            other => panic!("expected Table, got {other:?}"),
        }
    }

    #[test]
    fn flattening_stays_within_the_column_and_cell_budgets() {
        // 244 rows x 1024 columns fits before flattening, but each column's
        // 6-key object would expand to 6 columns -> 6,144 columns.
        let wide: serde_json::Map<String, Value> = (0..MAX_COLUMNS)
            .map(|i| {
                (
                    format!("k{i}"),
                    json!({"a": i, "b": i, "c": i, "d": i, "e": i, "f": i}),
                )
            })
            .collect();
        let mut items = vec![Value::Object(wide)];
        items.extend((1..244).map(|_| json!({})));
        let c = compact(&items, &cfg());
        match &c {
            Compaction::Table { schema, rows, .. } => {
                assert!(
                    schema.fields.len() <= MAX_COLUMNS,
                    "flattening produced {} columns",
                    schema.fields.len()
                );
                assert!(rows.len() * schema.fields.len() <= MAX_CELLS);
            }
            other => panic!("expected a bounded Table, got {other:?}"),
        }
        assert!(declared_cells(&c) <= MAX_CELLS);

        // 2,400 rows x 100 columns is 240,000 cells, leaving room for only
        // 10,000 more; flattening 100 6-key objects would add 1,200,000.
        let wide: serde_json::Map<String, Value> = (0..100)
            .map(|i| {
                (
                    format!("k{i}"),
                    json!({"a": i, "b": i, "c": i, "d": i, "e": i, "f": i}),
                )
            })
            .collect();
        let mut items = vec![Value::Object(wide)];
        items.extend((1..2400).map(|_| json!({})));
        let c = compact(&items, &cfg());
        match &c {
            Compaction::Table { schema, .. } => {
                assert_eq!(schema.fields.len(), 100, "flattening must be skipped");
            }
            other => panic!("expected Table, got {other:?}"),
        }
        assert!(declared_cells(&c) <= MAX_CELLS);
    }

    #[test]
    fn nested_tables_share_the_cell_budget_and_fallback_round_trips() {
        // Each nested table declares 84 x 1000 = 84,000 cells; three would
        // total 252,000, over the shared 250,000-cell tree budget.
        let nested = || -> Value {
            let mut rows = vec![Value::Object(
                (0..1000).map(|i| (format!("k{i}"), json!(i))).collect(),
            )];
            rows.extend((1..84).map(|_| json!({})));
            Value::Array(rows)
        };
        let items = vec![
            json!({"a": nested()}),
            json!({"b": nested()}),
            json!({"c": nested()}),
        ];
        let c = compact(&items, &cfg());
        assert!(matches!(&c, Compaction::Table { .. }));
        assert!(
            declared_cells(&c) <= MAX_CELLS,
            "nested tables declared {} cells",
            declared_cells(&c)
        );
        assert_eq!(
            nested_table_count(&c),
            2,
            "the third nested table must stay a JSON array"
        );
        use super::super::{decodes_to, CsvSchemaFormatter, Formatter};
        let rendered = CsvSchemaFormatter::new().format(&c);
        assert!(
            decodes_to(&rendered, &items),
            "nested fallback render must round-trip"
        );
    }

    #[test]
    fn bucket_budget_overrun_falls_back_to_untouched() {
        // Two buckets of 125 rows x 1001 columns each declare 250,250
        // cells; the shared budget declines the second bucket, and the
        // whole-array fallback (250 x 1001 = 250,250) is over MAX_CELLS.
        let mut items = Vec::new();
        for kind in ["a", "b"] {
            let mut row = serde_json::Map::new();
            row.insert("kind".into(), json!(kind));
            for i in 0..1000 {
                row.insert(format!("k{i}"), json!(i));
            }
            items.push(Value::Object(row));
            items.extend((1..125).map(|_| json!({"kind": kind})));
        }
        assert!(matches!(compact(&items, &cfg()), Compaction::Untouched(_)));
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
