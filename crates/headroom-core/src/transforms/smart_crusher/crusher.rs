//! `SmartCrusher` struct — top-level entry point for compression.
//!
//! Owns the `config`, `anchor_selector`, `scorer`, and `analyzer`
//! singletons that every per-message call needs. Constructed once
//! per process; the struct is `Send + Sync` so it can sit behind an
//! `Arc` in a multi-threaded proxy.
//!
//! This module ports three Python entry points:
//!
//! - `_execute_plan` (line 3617) → `SmartCrusher::execute_plan`
//! - `_crush_array`  (line 2400) → `SmartCrusher::crush_array`
//! - `_crush_mixed_array` (line 2914) → `SmartCrusher::crush_mixed_array`
//!
//! # Stubs that match Python's "everything-disabled" path
//!
//! Python's `_crush_array` calls into TOIN (cross-user pattern
//! learning), feedback (per-tool compression hints), CCR (compress-
//! cache-retrieve store), and telemetry. All four are large separate
//! systems with their own state. For the like-for-like port at Stage
//! 3c.1, we mirror Python's behavior **when those subsystems are
//! disabled**:
//!
//! - **TOIN**: never produces a recommendation, never overrides
//!   `effective_max_items`, never injects preserve_fields/strategy/level.
//! - **Feedback**: never produces hints; default `effective_max_items`.
//! - **CCR**: `enabled=false`; result has `ccr_hash = None`.
//! - **Telemetry**: no-op.
//! - **`_compress_text_within_items`**: pass-through (returns input
//!   unchanged) since text compression has its own port pipeline.
//! - **Dropped-item summary**: empty string.
//!
//! Parity fixtures will be recorded with all four disabled on the
//! Python side, locking byte-equal output. The TOIN/CCR/feedback
//! integration ports happen later (Stage 3c.2 follow-ups).

use std::collections::BTreeSet;
use std::sync::Arc;

use serde_json::Value;

use super::analyzer::SmartAnalyzer;
use super::builder::SmartCrusherBuilder;
use super::classifier::{classify_array, ArrayType};
use super::compaction::{
    classify_cell, emit_opaque_ccr_marker, try_parse_json_container, CellClass, ClassifyConfig,
    CompactConfig, Compaction, CompactionStage,
};
use super::config::SmartCrusherConfig;
use super::crushers::{compute_k_split, crush_number_array, crush_string_array};
use super::planning::SmartCrusherPlanner;
use super::traits::{Constraint, CrushEvent, Observer};
use super::types::{CompressionPlan, CompressionStrategy, CrushResult};
use crate::ccr::CcrStore;
use crate::relevance::RelevanceScorer;
use crate::transforms::adaptive_sizer::compute_optimal_k;
use crate::transforms::anchor_selector::AnchorSelector;

/// CCR writes held back until [`Self::commit`]: a lossless candidate's
/// opaque blobs are stored only if the candidate ships. Keyed by hash, so
/// a blob repeated across rows is held once.
#[derive(Default)]
struct StagedCcrWrites(std::sync::Mutex<std::collections::HashMap<String, String>>);

impl StagedCcrWrites {
    /// Store the blobs in `wanted` (the shipped compaction's
    /// [`Compaction::opaque_hashes`]), and only those: a column settled
    /// back to JSON stages blobs the render does not use. Checks the
    /// whole set before writing anything: false when one was never
    /// staged or the store cannot hold them all at once. Writes in sorted
    /// order, so the outcome does not depend on iteration order.
    ///
    /// A re-stored hash keeps its old place in a FIFO store's eviction
    /// order, so this batch's new blobs can evict an older one it needs.
    /// Each pass re-stores what went missing, now as a fresh entry; once
    /// every needed blob is fresh, evictions only take older, unneeded
    /// entries, so a set that fits is in place after at most
    /// `wanted.len()` extra passes. Still missing then (a concurrent
    /// writer, say): false, and the render must not ship.
    fn commit(&self, store: &dyn CcrStore, wanted: &BTreeSet<&str>) -> bool {
        let writes = std::mem::take(&mut *self.0.lock().unwrap_or_else(|e| e.into_inner()));
        let fits = !store.capacity().is_some_and(|cap| wanted.len() > cap);
        if !fits || !wanted.iter().all(|hash| writes.contains_key(*hash)) {
            return false;
        }
        let mut missing: Vec<&str> = wanted.iter().copied().collect();
        for _ in 0..=wanted.len() {
            for hash in &missing {
                store.put(hash, &writes[*hash]);
            }
            // Re-check the whole set: this pass's writes may have evicted
            // blobs an earlier pass already confirmed.
            missing = wanted
                .iter()
                .copied()
                .filter(|hash| store.get(hash).is_none())
                .collect();
            if missing.is_empty() {
                return true;
            }
        }
        false
    }
}

impl CcrStore for StagedCcrWrites {
    fn put(&self, hash: &str, payload: &str) {
        let mut writes = self.0.lock().unwrap_or_else(|e| e.into_inner());
        writes.insert(hash.to_string(), payload.to_string());
    }

    fn get(&self, hash: &str) -> Option<String> {
        let writes = self.0.lock().unwrap_or_else(|e| e.into_inner());
        writes.get(hash).cloned()
    }

    fn len(&self) -> usize {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

/// A `text_max` under which an array becomes an exact table or stays as it
/// is: no readable text is hidden and no row is dropped.
const HIDE_NOTHING: usize = 0;

type ProseHook<'a> = dyn Fn(&str, &str) -> Option<(String, String)> + 'a;

/// Return type for `crush_array`.
///
/// Two operating paths feed the same result type:
///
/// - **Lossless path** — input compacted to a smaller inline form
///   (e.g. CSV+schema). Nothing dropped; `compacted` is populated;
///   `ccr_hash` is `None` (no retrieval needed because everything is
///   already in the prompt).
/// - **Lossy path** — input compressed by row-dropping. `items` holds
///   the kept subset; `ccr_hash` is `Some(hash)` so the runtime can
///   cache the **full original** keyed by that hash and serve it back
///   to the LLM via a retrieval tool call. **No data is lost** —
///   "lossy" here means "compressed view inline; full payload cached
///   for tool retrieval," matching Python's CCR-Dropped semantics.
///
/// The runtime (PyO3 bridge / proxy server) owns the cache; this crate
/// computes the hash and emits a marker so the prompt knows where to
/// look.
pub struct CrushArrayResult {
    /// Kept items. For the lossless path this is the full original
    /// (nothing was dropped). For the lossy path this is the surviving
    /// subset; the rest is retrievable via `ccr_hash`.
    pub items: Vec<Value>,
    /// Strategy debug string. One of:
    /// - `"none:adaptive_at_limit"` / `"skip:<reason>"` — passthrough
    /// - `"lossless:table"` / `"lossless:buckets"` — lossless wins: the
    ///   render alone decodes to exactly the input
    /// - `"ccr_backed:table"` / `"ccr_backed:buckets"` — the render's
    ///   opaque cells are `<<ccr:...>>` markers; it decodes to the input
    ///   only with the CCR store, which holds every blob it references
    ///   when it ships (a render the store cannot hold does not ship)
    /// - `"smart_sample"` / `"top_n"` / `"cluster"` / `"time_series"` —
    ///   lossy path with row-dropping.
    pub strategy_info: String,
    /// 12-char SHA-256 hex prefix of the **full original input**.
    /// Populated when the lossy path dropped rows; the runtime is
    /// expected to cache the original items keyed by this hash so a
    /// retrieval tool can serve them back. `None` when nothing was
    /// dropped (lossless path or below adaptive_k boundary).
    pub ccr_hash: Option<String>,
    /// Marker text inserted into the prompt to advertise the CCR
    /// pointer (e.g. `<<ccr:abc123def456 42_rows_offloaded>>`). Empty
    /// when `ccr_hash` is `None`.
    pub dropped_summary: String,
    /// Rendered bytes from the compaction stage when the **lossless
    /// path** won. `None` for the lossy path or when compaction wasn't
    /// configured.
    pub compacted: Option<String>,
    /// Top-level [`Compaction`] variant tag — `"table"`, `"buckets"`,
    /// `"ccr"`. Mirrors `compacted` — populated only when lossless won.
    pub compaction_kind: Option<&'static str>,
    /// `true` when `items[0]` is the `{"_constant_fields": {...}}`
    /// sentinel added by `factor_out_constants`, not a kept input row.
    pub constant_fields_sentinel: bool,
}

/// Top-level SmartCrusher.
///
/// Three pluggable extensions (Stage 3c.2 PR1):
/// - `scorer` — relevance scoring (`HybridScorer` by default).
/// - `constraints` — must-keep predicates (`KeepErrorsConstraint` +
///   `KeepStructuralOutliersConstraint` by default).
/// - `observers` — decision-stream telemetry (`TracingObserver` by
///   default).
///
/// Compose via [`SmartCrusherBuilder`]; or call `SmartCrusher::new()`
/// for the OSS default composition.
pub struct SmartCrusher {
    pub config: SmartCrusherConfig,
    pub anchor_selector: AnchorSelector,
    pub scorer: Box<dyn RelevanceScorer + Send + Sync>,
    pub analyzer: SmartAnalyzer,
    pub constraints: Vec<Box<dyn Constraint>>,
    pub observers: Vec<Box<dyn Observer>>,
    /// Optional lossless-first compaction stage (Stage 3c.2 PR2). When
    /// set, `crush_array` runs compaction up front and short-circuits
    /// the lossy path on success. When `None` (default OSS), parity
    /// with the pre-PR2 lossy-only pipeline is preserved exactly.
    pub compaction: Option<CompactionStage>,
    /// Optional CCR store. When set, the lossy path stashes the **full
    /// original** array into the store keyed by `ccr_hash` before
    /// returning — the runtime can then serve dropped rows back via
    /// retrieval tool calls. When `None`, hashes are still emitted but
    /// nothing is stored (legacy / parity mode).
    ///
    /// `Arc` so callers can keep their own handle to the same store
    /// (e.g. the proxy server holds it for retrieval lookups while
    /// SmartCrusher writes through it).
    pub ccr_store: Option<Arc<dyn CcrStore>>,
}

impl SmartCrusher {
    /// Opt-in variant used by structured pipeline owners that want to
    /// transform plain string leaves while preserving default callers.
    pub fn crush_with_prose_hook(
        &self,
        content: &str,
        query: &str,
        bias: f64,
        hook: &ProseHook<'_>,
    ) -> CrushResult {
        let start = std::time::Instant::now();
        let (compressed, was_modified, info) =
            self.smart_crush_content_with_hook(content, query, bias, Some(hook));
        let strategy = if info.is_empty() {
            "passthrough".to_string()
        } else {
            info
        };
        if !self.observers.is_empty() {
            let event = CrushEvent {
                strategy: strategy.clone(),
                input_bytes: content.len(),
                output_bytes: compressed.len(),
                elapsed_ns: start.elapsed().as_nanos() as u64,
                was_modified,
            };
            for observer in &self.observers {
                observer.on_event(&event);
            }
        }
        CrushResult {
            compressed,
            original: content.to_string(),
            was_modified,
            strategy,
        }
    }

    /// Construct with the OSS default composition: scorer + constraints +
    /// observer + **lossless-first compaction stage**. Calling
    /// `crush_array` runs the dispatch:
    ///
    /// 1. Try the lossless compactor.
    /// 2. If savings ratio ≥ `config.lossless_min_savings_ratio`
    ///    (default `0.30`), ship lossless — `compacted` populated,
    ///    `ccr_hash = None`, nothing dropped.
    /// 3. Otherwise fall through to the lossy path — drop rows,
    ///    populate `ccr_hash` with a hash of the full original so the
    ///    runtime can cache the payload for tool retrieval.
    ///
    /// **No data is ever lost.** The lossy path moves dropped rows to
    /// CCR cache, not to nowhere — same semantics as Python's
    /// SmartCrusher with CCR enabled.
    pub fn new(config: SmartCrusherConfig) -> Self {
        // Carry the compaction heuristics from the crusher config into
        // the compaction stage; everything not exposed on
        // SmartCrusherConfig keeps its CompactConfig default.
        let compact_cfg = CompactConfig {
            core_field_fraction: config.compaction_core_field_fraction,
            heterogeneous_core_ratio: config.compaction_heterogeneous_core_ratio,
            max_flatten_inner_keys: config.compaction_max_flatten_inner_keys,
            min_buckets: config.compaction_min_buckets,
            max_buckets: config.compaction_max_buckets,
            // Honor the CCR marker gate for opaque-blob cells too (not just
            // the row-drop path), so `enable_ccr_marker=false` yields
            // marker-free, lossless output. Fixes #1091.
            classify: ClassifyConfig {
                emit_opaque_markers: config.opaque_markers_enabled(),
                ..ClassifyConfig::default()
            },
            ..CompactConfig::default()
        };
        SmartCrusherBuilder::new(config)
            .with_default_oss_setup()
            .with_compaction(CompactionStage::csv_schema(compact_cfg))
            .with_default_ccr_store()
            .build()
    }

    /// Construct WITHOUT the compaction stage. Pre-PR4 behavior:
    /// `crush_array` skips the lossless attempt and runs the lossy
    /// path directly (still with CCR-Dropped retrieval markers from
    /// PR4). Used by:
    ///
    /// - The 17 legacy parity fixtures (recorded against the
    ///   lossy-only path; using this constructor preserves byte-equal
    ///   coverage).
    /// - Callers who explicitly don't want lossless attempts (e.g.
    ///   workloads where the compactor's overhead isn't worth the
    ///   modest tabular wins).
    pub fn without_compaction(config: SmartCrusherConfig) -> Self {
        SmartCrusherBuilder::new(config)
            .with_default_oss_setup()
            .with_default_ccr_store()
            .build()
    }

    /// Construct like [`SmartCrusher::new`] but with the compaction
    /// stage's formatter chosen by name (`"csv-schema"`, `"json"`,
    /// `"markdown-kv"`). `None` for unknown names — callers own the
    /// fallback/error policy. `"csv-schema"` is equivalent to `new`.
    pub fn with_compaction_format(config: SmartCrusherConfig, format_name: &str) -> Option<Self> {
        let mut stage = CompactionStage::from_format_name(format_name)?;
        stage.config.classify.emit_opaque_markers = config.opaque_markers_enabled();
        Some(
            SmartCrusherBuilder::new(config)
                .with_default_oss_setup()
                .with_compaction(stage)
                .with_default_ccr_store()
                .build(),
        )
    }

    /// Begin a builder chain for custom composition. The Enterprise
    /// entry point: swap the scorer, add business-rule constraints,
    /// attach an audit observer.
    pub fn builder(config: SmartCrusherConfig) -> SmartCrusherBuilder {
        SmartCrusherBuilder::new(config)
    }

    /// Construct with a custom scorer (legacy convenience). Equivalent
    /// to `SmartCrusher::builder(config).with_scorer(scorer).with_default_oss_setup().build()`
    /// minus the default scorer override; preserved for backward
    /// compatibility with pre-PR1 callers.
    pub fn with_scorer(
        config: SmartCrusherConfig,
        scorer: Box<dyn RelevanceScorer + Send + Sync>,
    ) -> Self {
        SmartCrusherBuilder::new(config)
            .with_scorer(scorer)
            .add_default_oss_constraints()
            .build()
    }

    /// Construct directly from owned parts. Used by
    /// [`SmartCrusherBuilder::build`] — not part of the public stable
    /// API. Prefer the builder.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        config: SmartCrusherConfig,
        anchor_selector: AnchorSelector,
        scorer: Box<dyn RelevanceScorer + Send + Sync>,
        analyzer: SmartAnalyzer,
        constraints: Vec<Box<dyn Constraint>>,
        observers: Vec<Box<dyn Observer>>,
        compaction: Option<CompactionStage>,
        ccr_store: Option<Arc<dyn CcrStore>>,
    ) -> Self {
        SmartCrusher {
            config,
            anchor_selector,
            scorer,
            analyzer,
            constraints,
            observers,
            compaction,
            ccr_store,
        }
    }

    /// Handle to the CCR store, if configured. Used by the runtime
    /// (proxy server, PyO3 bridge) to look up originals when retrieval
    /// tool calls fire.
    pub fn ccr_store(&self) -> Option<&Arc<dyn CcrStore>> {
        self.ccr_store.as_ref()
    }

    fn planner(&self) -> SmartCrusherPlanner<'_> {
        SmartCrusherPlanner::new(
            &self.config,
            &self.anchor_selector,
            &*self.scorer,
            &self.analyzer,
            &self.constraints,
        )
    }

    /// Execute a `CompressionPlan` against `items`, returning the
    /// kept-items list in original-array order. Mirrors Python's
    /// `_execute_plan` (line 3617-3633).
    ///
    /// Schema-preserving by default: each kept item is cloned unchanged.
    /// No summary objects, generated fields, or wrapper metadata.
    ///
    /// When `factor_out_constants` is enabled (default off), fields the
    /// analyzer found constant across ALL items are stripped from each
    /// kept object and emitted once in a leading
    /// `{"_constant_fields": {...}}` sentinel — same output-shape
    /// convention as the `_ccr_dropped` sentinel. Stripping is
    /// defensive: a key is only removed from an item when its value
    /// equals the recorded constant, so a drifted item keeps its own
    /// value. The CCR store always holds the full unfactored original.
    pub fn execute_plan(&self, plan: &CompressionPlan, items: &[Value]) -> Vec<Value> {
        self.execute_plan_tracked(plan, items).0
    }

    /// [`Self::execute_plan`], plus whether it prepended the
    /// `_constant_fields` sentinel (an input row can have the same shape).
    fn execute_plan_tracked(&self, plan: &CompressionPlan, items: &[Value]) -> (Vec<Value>, bool) {
        let mut sentinel_added = false;
        let mut indices = plan.keep_indices.clone();
        indices.sort_unstable();
        let mut kept: Vec<Value> = indices
            .into_iter()
            .filter(|&idx| idx < items.len())
            .map(|idx| items[idx].clone())
            .collect();

        if self.config.factor_out_constants && !plan.constant_fields.is_empty() && kept.len() >= 2 {
            let mut any_stripped = false;
            for item in kept.iter_mut() {
                if let Value::Object(map) = item {
                    for (key, constant) in &plan.constant_fields {
                        if map.get(key) == Some(constant) {
                            map.remove(key);
                            any_stripped = true;
                        }
                    }
                }
            }
            if any_stripped {
                let mut sentinel = serde_json::Map::new();
                sentinel.insert(
                    "_constant_fields".to_string(),
                    Value::Object(plan.constant_fields.clone().into_iter().collect()),
                );
                kept.insert(0, Value::Object(sentinel));
                sentinel_added = true;
            }
        }

        (kept, sentinel_added)
    }

    /// Top-level entry point. Mirrors Python `SmartCrusher.crush`
    /// (line 1581-1603) — used by `ContentRouter` when routing JSON
    /// arrays.
    ///
    /// Parses `content` as JSON, recursively processes it (compressing
    /// arrays at every depth via the appropriate per-type crusher),
    /// then returns original bytes for unchanged values. Transformed
    /// values use compact JSON, unescaped Unicode, and insertion order.
    ///
    /// Returns a `CrushResult` with:
    /// - `compressed`: transformed JSON, or original bytes on passthrough.
    /// - `original`: the input string (unmodified).
    /// - `was_modified`: whether processing changed the parsed JSON value.
    /// - `strategy`: combined strategy info from all crushed arrays
    ///   (or `"passthrough"`).
    pub fn crush(&self, content: &str, query: &str, bias: f64) -> CrushResult {
        let start = std::time::Instant::now();
        let (compressed, was_modified, info) = self.smart_crush_content(content, query, bias);
        let strategy = if info.is_empty() {
            "passthrough".to_string()
        } else {
            info
        };

        // Fire one event per top-level crush. Cheap when no observers
        // are configured (`for o in &[]` is a single null-pointer
        // check); cheap when only `TracingObserver` is configured if
        // the subscriber filters `debug` out (the default in
        // production). Custom observers — audit logs, Loop training
        // stream, metrics — pay whatever they pay.
        if !self.observers.is_empty() {
            let event = CrushEvent {
                strategy: strategy.clone(),
                input_bytes: content.len(),
                output_bytes: compressed.len(),
                elapsed_ns: start.elapsed().as_nanos() as u64,
                was_modified,
            };
            for observer in &self.observers {
                observer.on_event(&event);
            }
        }

        CrushResult {
            compressed,
            original: content.to_string(),
            was_modified,
            strategy,
        }
    }

    /// Apply recursive JSON transforms without rewriting unchanged values.
    /// Actual transformations use compact JSON; unchanged values retain
    /// the original bytes, including whitespace and escapes.
    ///
    /// Returns `(crushed_content, was_modified, info)`.
    pub fn smart_crush_content(
        &self,
        content: &str,
        query_context: &str,
        bias: f64,
    ) -> (String, bool, String) {
        self.smart_crush_content_with_hook(content, query_context, bias, None)
    }

    fn smart_crush_content_with_hook(
        &self,
        content: &str,
        query_context: &str,
        bias: f64,
        prose_hook: Option<&ProseHook<'_>>,
    ) -> (String, bool, String) {
        // serde_json reads `$serde_json::private::*` keys as numbers or raw
        // values, so the parsed value would not be the text: leave it alone.
        if super::compaction::has_serde_private_key(content) {
            return (content.to_string(), false, String::new());
        }
        let Ok(parsed) = serde_json::from_str::<Value>(content) else {
            return (content.to_string(), false, String::new());
        };

        // The hook's markers point into its caller's store, not ours.
        let hook_refs = std::cell::RefCell::new(BTreeSet::new());
        let recording = |s: &str, q: &str| {
            let out = prose_hook?(s, q)?;
            hook_refs
                .borrow_mut()
                .extend(ccr_references(&out.0).map(str::to_string));
            Some(out)
        };
        let hook = prose_hook.map(|_| &recording as &ProseHook<'_>);
        // A string that is most of the document is the answer itself: hiding it
        // only makes the model fetch it back. Measured on the compact form:
        // `\u` escapes and indentation would make the text look small.
        let text_max =
            crate::transforms::anchor_selector::python_safe_json_dumps(&parsed).len() / 2;
        let (mut crushed, mut info) =
            self.process_value_with_hook(&parsed, 0, query_context, bias, hook, text_max);
        // Many smaller texts can add up to the answer too: then hide nothing
        // readable, rows included (the hook's own markers hide text too).
        if self.hidden_text_bytes(&crushed, &parsed) > text_max {
            (crushed, info) =
                self.process_value_with_hook(&parsed, 0, query_context, bias, None, HIDE_NOTHING);
        }

        // An unchanged value is passthrough, regardless of container type
        // or whitespace. Preserve its bytes, escapes, and numeric forms
        // instead of advertising re-serialization as compression. Keep
        // diagnostic strategy information for decisions that made no edit.
        if crushed == parsed {
            return (content.to_string(), false, info);
        }
        // `parsed` kept only the last value of a repeated key; a rewrite
        // from it would drop the others without a trace (and a lossless
        // check against `parsed` cannot see that). Leave such JSON alone.
        if !super::compaction::keys_are_unique(content) {
            return (content.to_string(), false, String::new());
        }

        // Each array commits its own blobs, so a later sibling's commit
        // can evict an earlier one's: check the document as it ships.
        if !self.new_references_resolve(&crushed, &parsed, &hook_refs.borrow()) {
            return (content.to_string(), false, String::new());
        }

        // Re-serialize with Python `safe_json_dumps` formatting:
        // compact `(",", ":")` separators + `ensure_ascii=False`,
        // preserving object-key insertion order. Matches the Python
        // SmartCrusher output bytes the proxy writes. When descendants
        // actually change, this path keeps strategy attribution.
        let result = crate::transforms::anchor_selector::python_safe_json_dumps(&crushed);
        let was_modified = result != content.trim();
        (result, was_modified, info)
    }

    /// True when every CCR reference in `crushed` that neither the input
    /// (`parsed`) already held nor the prose hook wrote (`external`)
    /// resolves in the store. Without a store nothing here writes one:
    /// nothing to check. Each document is walked once.
    fn new_references_resolve(
        &self,
        crushed: &Value,
        parsed: &Value,
        external: &BTreeSet<String>,
    ) -> bool {
        let Some(store) = &self.ccr_store else {
            return true;
        };
        let existing = value_references(parsed);
        value_references(crushed)
            .into_iter()
            .all(|h| existing.contains(h) || external.contains(h) || store.get(h).is_some())
    }

    /// Bytes of readable text (anything but base64) that `crushed` hides
    /// behind opaque markers `parsed` did not already hold, or in rows it
    /// dropped. Of a dropped row only the long texts count, the ones an
    /// opaque marker could have replaced: sampling short records stays.
    fn hidden_text_bytes(&self, crushed: &Value, parsed: &Value) -> usize {
        let Some(store) = &self.ccr_store else {
            return 0;
        };
        let existing = value_references(parsed);
        let mut total = 0;
        let mut stack = vec![crushed];
        while let Some(v) = stack.pop() {
            match v {
                Value::String(s) if s.contains("<<ccr:") => {
                    if let Some(inner) = try_parse_json_container(s) {
                        total += self.hidden_text_bytes(&inner, parsed);
                        continue;
                    }
                    for marker in s.split("<<ccr:").skip(1) {
                        let hash = hex_prefix(marker);
                        let kind = &marker[hash.len()..];
                        if kind.starts_with(',')
                            && !kind.starts_with(",base64,")
                            && !existing.contains(hash)
                        {
                            total += store.get(hash).map_or(0, |text| text.len());
                        }
                    }
                }
                Value::Array(xs) => {
                    let sampled = xs.last().and_then(|l| self.sampled_rows(l, &existing));
                    match sampled {
                        Some(rows) => {
                            total += long_text_bytes(&rows).saturating_sub(long_text_bytes(v));
                        }
                        None => stack.extend(xs),
                    }
                }
                Value::Object(o) => stack.extend(o.values()),
                _ => {}
            }
        }
        total
    }

    /// The rows an array held before sampling, when `last` is its
    /// dropped-rows sentinel (one that `existing` did not already hold).
    fn sampled_rows(&self, last: &Value, existing: &BTreeSet<&str>) -> Option<Value> {
        let sentinel = last.as_str().or_else(|| last["_ccr_dropped"].as_str())?;
        let marker = sentinel.split("<<ccr:").nth(1)?;
        let hash = hex_prefix(marker);
        if !marker.ends_with("_offloaded>>") || existing.contains(hash) {
            return None;
        }
        serde_json::from_str(&self.ccr_store.as_ref()?.get(hash)?).ok()
    }

    /// Maximum recursion depth for nested JSON. Mirrors Python's
    /// `_MAX_PROCESS_DEPTH = 50`. Beyond this, values are returned as-is.
    const MAX_PROCESS_DEPTH: usize = 50;

    /// Recursively process a value, crushing arrays where appropriate.
    /// Mirrors Python `_process_value` (line 2307-2398).
    ///
    /// Returns `(processed_value, info_string)`. CCR markers are
    /// stubbed (Python's tuple has a third element for them — Rust's
    /// version omits since we never produce markers in this stage).
    pub fn process_value(
        &self,
        value: &Value,
        depth: usize,
        query_context: &str,
        bias: f64,
    ) -> (Value, String) {
        self.process_value_with_hook(value, depth, query_context, bias, None, usize::MAX)
    }

    fn process_value_with_hook(
        &self,
        value: &Value,
        depth: usize,
        query_context: &str,
        bias: f64,
        prose_hook: Option<&ProseHook<'_>>,
        text_max: usize,
    ) -> (Value, String) {
        if depth >= Self::MAX_PROCESS_DEPTH {
            return (value.clone(), String::new());
        }

        let mut info_parts: Vec<String> = Vec::new();

        match value {
            Value::Array(arr) => {
                let n = arr.len();
                if n >= self.config.min_items_to_analyze {
                    let arr_type = classify_array(arr);
                    match arr_type {
                        ArrayType::DictArray => {
                            let mut rows: Vec<Value> = Vec::with_capacity(n);
                            if let Some(hook) = prose_hook {
                                for item in arr {
                                    if let Value::Object(map) = item {
                                        let mut processed = serde_json::Map::new();
                                        for (k, v) in map {
                                            let (p_val, p_info) = self.process_value_with_hook(
                                                v,
                                                depth + 1,
                                                query_context,
                                                bias,
                                                Some(hook),
                                                text_max,
                                            );
                                            processed.insert(k.clone(), p_val);
                                            if !p_info.is_empty() {
                                                info_parts.push(p_info);
                                            }
                                        }
                                        rows.push(Value::Object(processed));
                                    } else {
                                        rows.push(item.clone());
                                    }
                                }
                            } else {
                                rows.extend(arr.iter().cloned());
                            }

                            // `arr` (not `rows`) is what the CCR marker must
                            // resolve to: `rows` may already be prose-
                            // compressed / marker-substituted by the hook.
                            let result = self.crush_array_with_source(
                                &rows,
                                arr,
                                query_context,
                                bias,
                                text_max,
                            );
                            // Adaptive sizing can decide to keep every row even after the
                            // analysis threshold is crossed. Match the below-threshold path
                            // so nested values still receive their own safe transforms.
                            if result.strategy_info.starts_with("none:") {
                                info_parts.push(format!(
                                    "{}({}->{})",
                                    result.strategy_info,
                                    n,
                                    result.items.len()
                                ));
                                if prose_hook.is_some() {
                                    return (Value::Array(rows), info_parts.join(","));
                                }

                                let mut processed: Vec<Value> = Vec::with_capacity(n);
                                for item in arr {
                                    let (p_item, p_info) = self.process_value_with_hook(
                                        item,
                                        depth + 1,
                                        query_context,
                                        bias,
                                        prose_hook,
                                        text_max,
                                    );
                                    processed.push(p_item);
                                    if !p_info.is_empty() {
                                        info_parts.push(p_info);
                                    }
                                }
                                return (Value::Array(processed), info_parts.join(","));
                            }
                            // Lossless path won → substitute the array
                            // with the compacted string in place. This
                            // makes the lossless win visible to the
                            // public `crush()` API: the output JSON
                            // has a string where the array used to be.
                            // The wrapping JSON structure is preserved.
                            if let Some(rendered) = result.compacted {
                                info_parts.push(format!(
                                    "{}({}->len={})",
                                    result.strategy_info,
                                    n,
                                    rendered.len()
                                ));
                                return (Value::String(rendered), info_parts.join(","));
                            }
                            info_parts.push(format!(
                                "{}({}->{})",
                                result.strategy_info,
                                n,
                                result.items.len()
                            ));
                            // Lossy path with rows dropped → append a
                            // CCR-Dropped sentinel object as the last
                            // element of the kept-items array. This is
                            // the **only** place the LLM sees the
                            // `<<ccr:HASH ...>>` pointer in the prompt.
                            // Without this, the store has the data but
                            // no model can ever ask for it.
                            //
                            // Sentinel shape: `{"_ccr_dropped":
                            // "<<ccr:HASH N_rows_offloaded>>"}` —
                            // preserves "array-of-objects" shape so
                            // downstream consumers iterating with
                            // `x.get(...)` keep working; the well-known
                            // `_ccr_dropped` key signals metadata
                            // unambiguously.
                            let mut items = result.items;
                            if !result.dropped_summary.is_empty() {
                                let mut sentinel = serde_json::Map::new();
                                sentinel.insert(
                                    "_ccr_dropped".to_string(),
                                    Value::String(result.dropped_summary),
                                );
                                items.push(Value::Object(sentinel));
                            }
                            return (Value::Array(items), info_parts.join(","));
                        }
                        ArrayType::StringArray if text_max != HIDE_NOTHING => {
                            let strs: Vec<&str> = arr.iter().filter_map(|v| v.as_str()).collect();
                            let (crushed, strategy) = crush_string_array(&strs, &self.config, bias);
                            info_parts.push(format!("{}({}->{})", strategy, n, crushed.len()));
                            let mut crushed_values: Vec<Value> =
                                crushed.into_iter().map(Value::String).collect();
                            // #3650: dropped strings get a retrievable
                            // sentinel — silent truncation is a data-loss
                            // bug even when the marker gate is on.
                            self.append_scalar_drop_sentinel(&mut crushed_values, arr);
                            return (Value::Array(crushed_values), info_parts.join(","));
                        }
                        ArrayType::NumberArray if text_max != HIDE_NOTHING => {
                            let (crushed, strategy) = crush_number_array(arr, &self.config, bias);
                            info_parts.push(format!("{}({}->{})", strategy, n, crushed.len()));
                            let mut crushed_values = crushed;
                            // #3650: same sentinel contract as StringArray.
                            self.append_scalar_drop_sentinel(&mut crushed_values, arr);
                            return (Value::Array(crushed_values), info_parts.join(","));
                        }
                        ArrayType::MixedArray if text_max != HIDE_NOTHING => {
                            let (crushed, strategy) =
                                self.crush_mixed_array(arr, query_context, bias);
                            info_parts.push(format!("{}({}->{})", strategy, n, crushed.len()));
                            let mut crushed_values = crushed;
                            // #3650: same sentinel contract as the
                            // StringArray/NumberArray arms.
                            self.append_scalar_drop_sentinel(&mut crushed_values, arr);
                            return (Value::Array(crushed_values), info_parts.join(","));
                        }
                        // NestedArray, BoolArray, Empty, HIDE_NOTHING → fall through
                        // to recursive descent.
                        _ => {}
                    }
                }

                // Below threshold or not crushable → recurse into items.
                let mut processed: Vec<Value> = Vec::with_capacity(n);
                for item in arr {
                    let (p_item, p_info) = self.process_value_with_hook(
                        item,
                        depth + 1,
                        query_context,
                        bias,
                        prose_hook,
                        text_max,
                    );
                    processed.push(p_item);
                    if !p_info.is_empty() {
                        info_parts.push(p_info);
                    }
                }
                (Value::Array(processed), info_parts.join(","))
            }
            Value::Object(map) => {
                // Object keys are never dropped. Object fields are
                // independent named properties, not interchangeable
                // sampled records, and the previous key-dropping
                // implementation violated the CCR reversibility
                // contract: it deleted keys (e.g. `tags`, `subtasks`
                // on MCP task payloads) with no retrieval marker, so
                // the data was unrecoverable (see #3650 / PR #3648).
                //
                // Recursing into the values is the whole job here:
                // nested arrays still get large-array compaction and
                // CCR-backed row offload, which stay reversible,
                // without deleting their enclosing keys.
                let mut processed = serde_json::Map::new();
                for (k, v) in map {
                    let (p_val, p_info) = self.process_value_with_hook(
                        v,
                        depth + 1,
                        query_context,
                        bias,
                        prose_hook,
                        text_max,
                    );
                    processed.insert(k.clone(), p_val);
                    if !p_info.is_empty() {
                        info_parts.push(p_info);
                    }
                }

                (Value::Object(processed), info_parts.join(","))
            }
            // Strings: walker-equivalent handling. Delegates to
            // `process_string` which parses stringified-JSON containers
            // (recursing through `process_value`) and CCR-substitutes
            // opaque blobs (with store-write so retrieval works).
            Value::String(s) => {
                self.process_string_with_hook(s, depth, query_context, bias, prose_hook, text_max)
            }
            // Other scalars — passthrough.
            _ => (value.clone(), String::new()),
        }
    }

    /// Walker-equivalent string handling. Mirrors `walker::walk_string`
    /// in `compaction/walker.rs` but lives on `SmartCrusher` so the
    /// public `crush()` path picks it up.
    ///
    /// Two cases:
    /// 1. **Stringified-JSON.** Strings that parse to a JSON object or
    ///    array → recurse via `process_value`, then re-emit the result
    ///    as a compact JSON string. The wrapping string is preserved
    ///    (so the parent JSON shape stays a string-typed field), but
    ///    its contents are processed end-to-end.
    /// 2. **Opaque blobs.** Strings classified as
    ///    [`CellClass::Opaque`] (long base64 / HTML / long-text) →
    ///    substitute with a `<<ccr:HASH,KIND,SIZE>>` marker. Same
    ///    format as `compaction::walker::format_ccr_marker` so
    ///    downstream consumers can pattern-match markers regardless
    ///    of which path emitted them.
    fn process_string_with_hook(
        &self,
        s: &str,
        depth: usize,
        query_context: &str,
        bias: f64,
        prose_hook: Option<&ProseHook<'_>>,
        text_max: usize,
    ) -> (Value, String) {
        let mut parsed_container_unchanged = false;
        // 1. Stringified-JSON: parse, recurse, re-render.
        if let Some(parsed) = try_parse_json_container(s) {
            let (processed, sub_info) = self.process_value_with_hook(
                &parsed,
                depth + 1,
                query_context,
                bias,
                prose_hook,
                text_max,
            );
            // If recursion produced something different, re-emit.
            // Special case: if the recursion returned a `Value::String`
            // (lossless compaction substituted the array with a
            // rendered CSV+schema string), use that string directly.
            // Re-encoding it as JSON would produce a quoted string
            // literal — double-encoded — which is not what callers
            // expect in the wrapping field. Embedded JSON that repeats
            // a key is kept as it is, like a top-level document (see
            // `smart_crush_content_with_hook`).
            if processed != parsed && super::compaction::keys_are_unique(s) {
                let rendered = match &processed {
                    Value::String(rendered_str) => rendered_str.clone(),
                    _ => serde_json::to_string(&processed).unwrap_or_else(|_| s.to_string()),
                };
                let info = if sub_info.is_empty() {
                    "string_json".to_string()
                } else {
                    format!("string_json[{sub_info}]")
                };
                return (Value::String(rendered), info);
            }
            parsed_container_unchanged = true;
        }

        // 2. Opaque blob: substitute with CCR marker AND stash the
        // original in the store (PR8) so retrieval works. Hash + format
        // identical to walker.rs via the shared helper — zero drift.
        // Gated by `enable_ccr_marker` so disabling markers stays lossless
        // here too (#1091).
        let cfg = ClassifyConfig {
            emit_opaque_markers: self.config.opaque_markers_enabled(),
            text_max_bytes: text_max,
            ..ClassifyConfig::default()
        };
        if let CellClass::Opaque(kind) = classify_cell(&Value::String(s.to_string()), &cfg) {
            match kind {
                super::compaction::OpaqueKind::Base64Blob
                | super::compaction::OpaqueKind::HtmlChunk => {
                    let marker = emit_opaque_ccr_marker(s, &kind, self.ccr_store.as_ref());
                    let kind_label = opaque_kind_label(&kind);
                    return (Value::String(marker), format!("string_ccr:{kind_label}"));
                }
                super::compaction::OpaqueKind::LongString
                | super::compaction::OpaqueKind::Other(_) => {}
            }
        }
        if !parsed_container_unchanged {
            if let Some(hook) = prose_hook {
                if let Some((compressed, key)) = hook(s, query_context) {
                    return (Value::String(compressed), format!("string_prose:{key}"));
                }
            }
        }

        if let CellClass::Opaque(kind) = classify_cell(&Value::String(s.to_string()), &cfg) {
            let marker = emit_opaque_ccr_marker(s, &kind, self.ccr_store.as_ref());
            let kind_label = opaque_kind_label(&kind);
            return (Value::String(marker), format!("string_ccr:{kind_label}"));
        }

        // 4. Plain string — passthrough.
        (Value::String(s.to_string()), String::new())
    }

    /// Compress an array of dict items.
    ///
    /// Direct port of `_crush_array` (Python line 2400-2687) with the
    /// optional subsystems (TOIN / CCR / feedback / telemetry) wired
    /// in their disabled-by-default behavior. See module-level docs
    /// for the rationale.
    ///
    /// # Pipeline
    ///
    /// 1. Compute `item_strings` once (used as input to adaptive
    ///    sizing and downstream relevance scoring).
    /// 2. `compute_optimal_k` → `adaptive_k`.
    /// 3. If `n <= adaptive_k`, return passthrough.
    /// 4. `analyzer.analyze_array(items)` → `analysis`.
    /// 5. If `analysis.recommended_strategy == Skip`, return passthrough
    ///    with a `skip:<reason>` strategy string.
    /// 6. `planner.create_plan(analysis, items, query_context, ...)`.
    /// 7. `execute_plan(plan, items)` → result.
    /// 8. Strategy info = `analysis.recommended_strategy.as_str()`.
    pub fn crush_array(&self, items: &[Value], query_context: &str, bias: f64) -> CrushArrayResult {
        self.crush_array_with_source(items, items, query_context, bias, usize::MAX)
    }

    /// [`crush_array`](Self::crush_array), but hashing and stashing
    /// `ccr_source` — not `items` — behind the row-drop marker.
    ///
    /// The two differ on the prose-hook path: there, `items` are rows whose
    /// leaves have ALREADY been rewritten (prose extractively compressed,
    /// opaque blobs swapped for `<<ccr:…>>` markers). Storing those as the
    /// entry's "original" hands a retrieving caller compressed output rather
    /// than the dropped rows — the data the marker promises is simply not in
    /// the store (#2694, same defect class as #1209). `ccr_source` is the
    /// pre-processing array, so the marker's hash and the stored bytes both
    /// describe what the model actually lost.
    fn crush_array_with_source(
        &self,
        items: &[Value],
        ccr_source: &[Value],
        query_context: &str,
        bias: f64,
        text_max: usize,
    ) -> CrushArrayResult {
        let item_strings: Vec<String> = items
            .iter()
            .map(|i| serde_json::to_string(i).unwrap_or_default())
            .collect();
        let item_str_refs: Vec<&str> = item_strings.iter().map(|s| s.as_str()).collect();

        let max_k = if self.config.max_items_after_crush > 0 {
            Some(self.config.max_items_after_crush)
        } else {
            None
        };
        let adaptive_k = compute_optimal_k(&item_str_refs, bias, 3, max_k);

        // Tier-1 boundary: array already small enough — passthrough,
        // nothing to compact, nothing to drop.
        if items.len() <= adaptive_k {
            return CrushArrayResult {
                items: items.to_vec(),
                strategy_info: "none:adaptive_at_limit".to_string(),
                ccr_hash: None,
                dropped_summary: String::new(),
                compacted: None,
                compaction_kind: None,
                constant_fields_sentinel: false,
            };
        }

        // ── Lossless-first attempt ──
        //
        // Run the compaction stage if present, then check the savings
        // ratio against `config.lossless_min_savings_ratio`. If the
        // lossless rendering shrinks the input by at least that much,
        // ship it — nothing dropped, no CCR retrieval needed.
        // Otherwise fall through to the lossy path.
        //
        // "Lossless" is checked, not assumed: csv-schema text must
        // decode back to exactly `items` (order, types, key order). Rows
        // whose keys disagree on order, or a key with a `.` that would
        // read back as a nested path, fail here and take the ordinary
        // path instead.
        if let Some(stage) = &self.compaction {
            // Thread the CCR store so opaque-blob `<<ccr:HASH,...>>` markers
            // emitted by lossless:table compaction are actually retrievable
            // (issue #1083); the row-drop lossy path below stores its own
            // payload separately.
            // The blobs go to a staging store first and reach the real
            // one only when the candidate ships, so a rejected render
            // leaves nothing unreachable behind.
            let staged = self
                .ccr_store
                .as_ref()
                .map(|_| Arc::new(StagedCcrWrites::default()));
            let staged_dyn = staged.clone().map(|s| s as Arc<dyn CcrStore>);
            let (c, rendered) = stage.run_with_text_limit(items, staged_dyn.as_ref(), text_max);
            if c.was_compacted() {
                let input_bytes = estimate_array_bytes(&item_strings);
                let savings_ratio = if input_bytes > 0 {
                    1.0 - (rendered.len() as f64 / input_bytes as f64)
                } else {
                    0.0
                };
                // The ratio first: it is cheap, the decode is not.
                // "lossless" means the text alone decodes to `items`. A
                // render whose opaque cells are CCR markers decodes only
                // with the store; it ships too, labelled `ccr_backed`.
                // A NaN minimum compares false both ways: read it as unmet.
                let min_ratio = self.config.lossless_min_savings_ratio;
                // When nothing may be hidden the other choice is the raw rows,
                // so any table wins that is smaller as it ships: escaped,
                // inside a JSON string.
                let too_little = if text_max == HIDE_NOTHING {
                    serde_json::to_string(&rendered).map_or(true, |s| s.len() >= input_bytes)
                } else {
                    savings_ratio < min_ratio
                };
                let label = if min_ratio.is_nan() || too_little {
                    None
                } else if stage.round_trips(&rendered, items) {
                    Some("lossless")
                } else {
                    let resolve = |hash: &str| staged.as_ref().and_then(|s| s.get(hash));
                    (staged.is_some() && stage.round_trips_with_ccr(&rendered, items, &resolve))
                        .then_some("ccr_backed")
                };
                // Every marker the render ships must be retrievable; a
                // render the store cannot back falls through below.
                let label = label.filter(|_| match (&staged, &self.ccr_store) {
                    (Some(staged), Some(store)) => {
                        staged.commit(store.as_ref(), &c.opaque_hashes())
                    }
                    _ => true,
                });
                if let Some(label) = label {
                    let kind = compaction_kind_str(&c);
                    return CrushArrayResult {
                        items: items.to_vec(), // nothing dropped
                        strategy_info: format!("{label}:{kind}"),
                        ccr_hash: None,
                        dropped_summary: String::new(),
                        compacted: Some(rendered),
                        compaction_kind: Some(kind),
                        constant_fields_sentinel: false,
                    };
                }
            }
        }

        if text_max == HIDE_NOTHING {
            return CrushArrayResult {
                items: items.to_vec(),
                strategy_info: "none:text_kept".to_string(),
                ccr_hash: None,
                dropped_summary: String::new(),
                compacted: None,
                compaction_kind: None,
                constant_fields_sentinel: false,
            };
        }

        // ── Strict lossless-only mode ──
        //
        // The lossless attempt above either shipped or didn't. Either way
        // `lossless_only` forbids the lossy row-drop fallback: dropping
        // rows needs a CCR marker to stay recoverable, and the whole
        // point of this mode is a marker-free, byte-recoverable result.
        // Leave the array uncompacted instead.
        if self.config.lossless_only {
            return CrushArrayResult {
                items: items.to_vec(),
                strategy_info: "lossless_only:uncompacted".to_string(),
                ccr_hash: None,
                dropped_summary: String::new(),
                compacted: None,
                compaction_kind: None,
                constant_fields_sentinel: false,
            };
        }

        // ── Lossy path: compress inline + cache full original via CCR ──
        //
        // The runtime caller (PyO3 bridge / proxy server) is expected
        // to stash the full input keyed by `ccr_hash` so a retrieval
        // tool can serve dropped rows back to the LLM on demand.
        // **No data is lost** — "lossy" here means "compressed view
        // inline; full payload retrievable via CCR cache."
        //
        // Load-bearing invariant: a `lossless_only` crusher MUST NOT
        // reach this point — the early return above guarantees it. The
        // Python per-call override (`crush(..., lossless_only=True)`)
        // relies on this: it swaps in a separate Rust crusher whose CCR
        // store stays empty precisely because no lossless_only run ever
        // executes the store write below. If that early return is ever
        // removed, the alternate crusher's store would diverge and
        // retrieval could resolve markers the prompt can't reference.
        debug_assert!(
            !self.config.lossless_only,
            "lossy path reached under lossless_only — the early return \
             above must keep this codepath (and its CCR store write) \
             unreachable in strict lossless mode",
        );

        let effective_max_items = adaptive_k;
        let analysis = self.analyzer.analyze_array(items);

        // Crushability gate: not safe to crush → passthrough, no CCR.
        if analysis.recommended_strategy == CompressionStrategy::Skip {
            let reason = match &analysis.crushability {
                Some(c) => format!("skip:{}", c.reason),
                None => String::new(),
            };
            return CrushArrayResult {
                items: items.to_vec(),
                strategy_info: reason,
                ccr_hash: None,
                dropped_summary: String::new(),
                compacted: None,
                compaction_kind: None,
                constant_fields_sentinel: false,
            };
        }

        let plan = self.planner().create_plan(
            &analysis,
            items,
            query_context,
            None, // preserve_fields (TOIN — stubbed)
            Some(effective_max_items),
            Some(&item_strings),
        );
        let (result, constant_fields_sentinel) = self.execute_plan_tracked(&plan, items);

        // Emit CCR-Dropped marker iff rows were actually dropped AND
        // the marker gate is on. **The marker is the cornerstone of
        // CCR's no-data-loss guarantee:** we hash the full original,
        // stash it in the configured store, and emit a marker pointing
        // at that hash. The runtime later serves the original back via
        // retrieval tool calls.
        //
        // When `enable_ccr_marker` is false (Python shim's path for
        // `ccr_config.enabled=False` or `inject_retrieval_marker=False`)
        // we keep the row drops (compression is still requested) but
        // skip the marker text and the store write — there's no point
        // storing a payload that nothing in the prompt can reference.
        // The `_constant_fields` sentinel is not a kept row.
        let dropped_count = items
            .len()
            .saturating_sub(result.len() - usize::from(constant_fields_sentinel));
        let (ccr_hash, dropped_summary) = if dropped_count > 0 && self.config.enable_ccr_marker {
            // Serialize the original array exactly ONCE. The hash is
            // taken over those bytes, and (if a store is configured) the
            // same bytes get stored — eliminating a redundant tree clone
            // (`items.to_vec()`) and a redundant `serde_json::to_string`
            // pass that the previous version did per dropped array.
            // `ccr_source` == `items` except on the prose-hook path, where
            // it is the pre-processing array — see `crush_array_with_source`.
            let canonical = canonical_array_json(ccr_source);
            let h = hash_canonical(&canonical);
            let marker = format!("<<ccr:{h} {dropped_count}_rows_offloaded>>");
            if let Some(store) = &self.ccr_store {
                store.put(&h, &canonical);
            }
            (Some(h), marker)
        } else {
            (None, String::new())
        };

        CrushArrayResult {
            items: result,
            strategy_info: analysis.recommended_strategy.as_str().to_string(),
            ccr_hash,
            dropped_summary,
            compacted: None,
            compaction_kind: None,
            constant_fields_sentinel,
        }
    }

    /// Compress a mixed-type array by grouping items by type and
    /// compressing each group with the appropriate handler.
    ///
    /// Direct port of `_crush_mixed_array` (Python line 2914-3013).
    ///
    /// Strategy:
    /// 1. Group by type (dict / str / number / list / null / bool / other).
    /// 2. For groups with >= `min_items_to_analyze` items: apply the
    ///    type-specific compressor.
    /// 3. For small groups: keep all items.
    /// 4. Reassemble in original order.
    ///
    /// Returns `(crushed_items, strategy_string)`.
    pub fn crush_mixed_array(
        &self,
        items: &[Value],
        query_context: &str,
        bias: f64,
    ) -> (Vec<Value>, String) {
        let n = items.len();
        if n <= 8 {
            return (items.to_vec(), "mixed:passthrough".to_string());
        }

        // Strict lossless mode: the string and number groups below are
        // sampled without a CCR marker, so keep every item instead. (The
        // dict group would already be kept whole by `crush_array`.)
        if self.config.lossless_only {
            return (items.to_vec(), "mixed:lossless_only".to_string());
        }

        // Group by type, tracking original indices.
        let mut groups: GroupBuckets = GroupBuckets::default();
        for (i, item) in items.iter().enumerate() {
            groups.push(group_key(item), i, item.clone());
        }

        let mut keep_indices: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
        let mut strategy_parts: Vec<String> = Vec::new();

        for (type_key, indices, values) in groups.into_iter() {
            // Small groups: keep all items.
            if values.len() < self.config.min_items_to_analyze {
                keep_indices.extend(&indices);
                continue;
            }

            match type_key {
                "dict" => {
                    let CrushArrayResult {
                        items: crushed,
                        constant_fields_sentinel,
                        ..
                    } = self.crush_array(&values, query_context, bias);
                    // Find which original indices survived by matching
                    // canonical-JSON serialization. Mirrors Python's
                    // `json.dumps(c, sort_keys=True, default=str)`-keyed
                    // set match. With `factor_out_constants`, kept rows
                    // come back stripped behind a leading sentinel, so the
                    // originals are stripped the same way before matching.
                    let constants = if constant_fields_sentinel {
                        crushed[0]["_constant_fields"].as_object()
                    } else {
                        None
                    };
                    let rows = &crushed[usize::from(constants.is_some())..];
                    let crushed_keys: std::collections::HashSet<String> =
                        rows.iter().map(canonical_json_for_match).collect();
                    for (i, idx) in indices.iter().enumerate() {
                        let key = match constants {
                            Some(c) => {
                                canonical_json_for_match(&strip_constant_fields(&values[i], c))
                            }
                            None => canonical_json_for_match(&values[i]),
                        };
                        if crushed_keys.contains(&key) {
                            keep_indices.insert(*idx);
                        }
                    }
                    strategy_parts.push(format!("dict:{}->{}", values.len(), rows.len()));
                }
                "str" => {
                    let strs: Vec<&str> = values.iter().filter_map(|v| v.as_str()).collect();
                    let (crushed, _) = crush_string_array(&strs, &self.config, bias);
                    let crushed_set: std::collections::HashSet<&str> =
                        crushed.iter().map(|s| s.as_str()).collect();
                    for (i, idx) in indices.iter().enumerate() {
                        if let Some(s) = values[i].as_str() {
                            if crushed_set.contains(s) {
                                keep_indices.insert(*idx);
                            }
                        }
                    }
                    strategy_parts.push(format!("str:{}->{}", values.len(), crushed.len()));
                }
                "number" => {
                    // Python: just adaptive sampling + outlier detection
                    // (no summary prefix). Keeps first/last by index
                    // and items >variance_threshold σ from mean.
                    let item_strings: Vec<String> = values.iter().map(|v| v.to_string()).collect();
                    let item_refs: Vec<&str> = item_strings.iter().map(|s| s.as_str()).collect();
                    let (_kt, kf, kl, _) = compute_k_split(&item_refs, &self.config, bias);

                    let kf = kf.min(values.len());
                    let kl = kl.min(values.len().saturating_sub(kf));
                    let first_idx: Vec<usize> = indices.iter().take(kf).copied().collect();
                    let last_idx: Vec<usize> =
                        indices.iter().rev().take(kl).copied().collect::<Vec<_>>();
                    keep_indices.extend(&first_idx);
                    keep_indices.extend(&last_idx);

                    // Outliers via finite-only stats.
                    let finite: Vec<f64> = values
                        .iter()
                        .filter_map(|v| v.as_f64().filter(|f| f.is_finite()))
                        .collect();
                    if finite.len() > 1 {
                        if let Some(mean_v) = super::stats_math::mean(&finite) {
                            if let Some(std_v) = super::stats_math::sample_stdev(&finite) {
                                if std_v > 0.0 {
                                    let threshold = self.config.variance_threshold * std_v;
                                    for (i, val) in values.iter().enumerate() {
                                        if let Some(num) = val.as_f64().filter(|f| f.is_finite()) {
                                            if (num - mean_v).abs() > threshold {
                                                keep_indices.insert(indices[i]);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    strategy_parts.push(format!("num:{}", values.len()));
                }
                _ => {
                    // list / bool / none / other → keep all items.
                    keep_indices.extend(&indices);
                }
            }
        }

        // Reassemble in original order.
        let result: Vec<Value> = keep_indices.iter().map(|&i| items[i].clone()).collect();
        let strategy = format!(
            "mixed:adaptive({}->{},{})",
            n,
            result.len(),
            strategy_parts.join(",")
        );
        (result, strategy)
    }

    /// Appends a visible, retrievable CCR sentinel to `kept` when items were
    /// dropped from `original` and the marker gate is on.
    ///
    /// Mirrors the dict-array path: the full original array is serialized
    /// once (`canonical_array_json`), hashed with the shared
    /// `hash_canonical` (SHA256, first 12 hex chars — the same scheme the
    /// Python bridge and retrieval use), and stored in the CCR store so
    /// the marker round-trips through retrieval. No-op when nothing was
    /// dropped or `enable_ccr_marker` is false.
    fn append_scalar_drop_sentinel(&self, kept: &mut Vec<Value>, original: &[Value]) {
        let dropped = original.len().saturating_sub(kept.len());
        if dropped == 0 || !self.config.enable_ccr_marker {
            return;
        }
        let canonical = canonical_array_json(original);
        let hash = hash_canonical(&canonical);
        if let Some(store) = &self.ccr_store {
            store.put(&hash, &canonical);
        }
        kept.push(Value::String(format!(
            "… {dropped} more items <<ccr:{hash} {dropped}_items_offloaded>>"
        )));
    }
}

// ---------- helpers ----------

/// The CCR hashes `text` points at: `<<ccr:HASH...>>` markers (opaque
/// blobs, dropped rows and items) and the json formatter's
/// `{"_ccr":"HASH"}` cells.
fn ccr_references(text: &str) -> impl Iterator<Item = &str> {
    let markers = text.split("<<ccr:").skip(1);
    let cells = text.split(r#""_ccr":""#).skip(1);
    markers
        .chain(cells)
        .map(hex_prefix)
        .filter(|h| !h.is_empty())
}

/// Every CCR reference in the strings and keys of `value`, once each.
fn value_references(value: &Value) -> BTreeSet<&str> {
    let mut refs = BTreeSet::new();
    let mut stack = vec![value];
    while let Some(v) = stack.pop() {
        match v {
            Value::String(s) => refs.extend(ccr_references(s)),
            Value::Array(xs) => stack.extend(xs),
            Value::Object(o) => {
                refs.extend(o.keys().flat_map(|k| ccr_references(k)));
                stack.extend(o.values());
            }
            _ => {}
        }
    }
    refs
}

/// Bytes of the strings in `value` that an opaque marker could replace,
/// base64 aside.
fn long_text_bytes(value: &Value) -> usize {
    let cfg = ClassifyConfig::default();
    let mut total = 0;
    let mut stack = vec![value];
    while let Some(v) = stack.pop() {
        match v {
            Value::String(s) => match classify_cell(v, &cfg) {
                CellClass::Opaque(super::compaction::OpaqueKind::Base64Blob) => {}
                CellClass::Opaque(_) => total += s.len(),
                CellClass::StringifiedJson(inner) => total += long_text_bytes(&inner),
                _ => {}
            },
            Value::Array(xs) => stack.extend(xs),
            Value::Object(o) => stack.extend(o.values()),
            _ => {}
        }
    }
    total
}

fn hex_prefix(s: &str) -> &str {
    let end = s.find(|c: char| !c.is_ascii_hexdigit()).unwrap_or(s.len());
    &s[..end]
}

/// Group key that mirrors Python's `_crush_mixed_array` switch on
/// `isinstance`. Note the bool-before-number ordering: in Python, bool
/// is a subclass of int, but JSON treats them as distinct types, so we
/// don't have the Python ordering hazard.
fn group_key(item: &Value) -> &'static str {
    match item {
        Value::Object(_) => "dict",
        Value::String(_) => "str",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::Array(_) => "list",
        Value::Null => "none",
    }
}

/// Group buckets keyed by the type-string. Preserves first-occurrence
/// order across keys so dict/str/number/list/none/bool always come out
/// in the same order — matters because `keep_indices` is built
/// incrementally and Python iterates `groups.items()` (insertion order
/// in 3.7+).
#[derive(Default)]
struct GroupBuckets {
    entries: Vec<(&'static str, Vec<usize>, Vec<Value>)>,
    index_of: std::collections::HashMap<&'static str, usize>,
}

impl GroupBuckets {
    fn push(&mut self, key: &'static str, idx: usize, value: Value) {
        match self.index_of.get(key).copied() {
            Some(i) => {
                self.entries[i].1.push(idx);
                self.entries[i].2.push(value);
            }
            None => {
                self.index_of.insert(key, self.entries.len());
                self.entries.push((key, vec![idx], vec![value]));
            }
        }
    }
}

impl IntoIterator for GroupBuckets {
    type Item = (&'static str, Vec<usize>, Vec<Value>);
    type IntoIter = std::vec::IntoIter<Self::Item>;
    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

/// Serialize a `Value` for membership comparison. Mirrors Python's
/// `json.dumps(c, sort_keys=True, default=str)` used by
/// `_crush_mixed_array` to match crushed dict items back to their
/// original indices. The `default=str` fallback only matters for
/// non-JSON-serializable Python values; in serde_json land everything
/// is already JSON-native, so plain canonical JSON suffices.
fn canonical_json_for_match(value: &Value) -> String {
    crate::transforms::anchor_selector::python_json_dumps_sort_keys(value)
}

/// `item` with the same defensive strip `execute_plan` applies: a key is
/// removed only when its value equals the recorded constant.
fn strip_constant_fields(item: &Value, constants: &serde_json::Map<String, Value>) -> Value {
    let mut item = item.clone();
    if let Value::Object(map) = &mut item {
        for (key, constant) in constants {
            if map.get(key) == Some(constant) {
                map.remove(key);
            }
        }
    }
    item
}

/// Maps a `Compaction` to a stable kind tag exposed via `CrushArrayResult`.
fn compaction_kind_str(c: &Compaction) -> &'static str {
    match c {
        Compaction::Table { .. } => "table",
        Compaction::Buckets { .. } => "buckets",
        Compaction::OpaqueRef { .. } => "ccr",
        Compaction::Untouched(_) => "untouched",
    }
}

/// Approximate byte size of `[v0, v1, ...]` JSON serialization, given
/// each item's already-serialized form. Adds 2 for outer brackets and
/// 1 per inter-item comma. Used by the lossless savings-ratio check.
fn estimate_array_bytes(item_strings: &[String]) -> usize {
    let payload: usize = item_strings.iter().map(|s| s.len()).sum();
    let separators = item_strings.len().saturating_sub(1);
    payload + separators + 2
}

/// Serialize `[v0, v1, ...]` once into the canonical JSON form used by
/// the CCR retrieval contract. `serde_json` writes a slice of `Value` as
/// the same bytes it would write for `Value::Array(items.to_vec())`, so
/// we skip the array-wrapper allocation and the deep tree clone it
/// requires. Used by both the hash (input) and the store payload (write).
fn canonical_array_json(items: &[Value]) -> String {
    serde_json::to_string(items).unwrap_or_default()
}

/// 12-char SHA-256 hex prefix of an already-serialized canonical JSON
/// string. Caller is responsible for producing the canonical form via
/// [`canonical_array_json`] (or another byte-equal serializer) — the
/// hash is over the bytes, so a stable serializer is the contract.
fn hash_canonical(canonical: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(canonical.as_bytes());
    h.finalize()
        .iter()
        .take(6)
        .map(|b| format!("{b:02x}"))
        .collect()
}

// `hash_array_for_ccr` (a test-only `canonical_array_json + hash_canonical`
// convenience) lived here previously but had no callers — clippy flagged
// it as dead code. Reintroduce as a test fixture if a future test wants
// the one-liner; production callsites inline both steps so the canonical
// bytes can be reused for the store payload.

// ─── PR5 walker-integration helpers (string handling) ──────────────────────
//
// Parse-as-JSON-container, marker formatting, and humanize-bytes used to
// live here as locals. PR8 extracted them into `compaction::walker` so
// `walker.rs` and `process_value` share one canonical implementation —
// killing the drift risk where the two paths could format markers
// differently. `process_string` now calls `try_parse_json_container` and
// `emit_opaque_ccr_marker` directly. Only `opaque_kind_label` survives
// here because `process_string`'s `string_ccr:<kind>` strategy-info
// label is local to this module's debug-string convention.

fn opaque_kind_label(kind: &super::compaction::OpaqueKind) -> &str {
    use super::compaction::OpaqueKind;
    match kind {
        OpaqueKind::Base64Blob => "base64",
        OpaqueKind::LongString => "string",
        OpaqueKind::HtmlChunk => "html",
        OpaqueKind::Other(s) => s.as_str(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Extracts the CCR hash from a scalar drop sentinel produced by
    /// `append_scalar_drop_sentinel`.
    fn scalar_sentinel_hash(s: &str) -> &str {
        let start = s.find("<<ccr:").expect("sentinel must carry a CCR marker") + 6;
        let end = s[start..].find(' ').expect("marker must have a tag") + start;
        &s[start..end]
    }

    /// Crushes a JSON array string and returns the parsed compressed array.
    fn crush_array_values(crusher: &SmartCrusher, items: &[Value]) -> Vec<Value> {
        let out = crusher.crush(&serde_json::to_string(items).unwrap(), "", 1.0);
        serde_json::from_str::<Value>(&out.compressed)
            .expect("compressed output is JSON")
            .as_array()
            .expect("output stays an array")
            .clone()
    }

    /// Looks up the stored original array for a sentinel's CCR hash.
    fn stored_original(crusher: &SmartCrusher, sentinel: &str) -> Vec<Value> {
        let hash = scalar_sentinel_hash(sentinel);
        let raw = crusher
            .ccr_store()
            .and_then(|store| store.get(hash))
            .expect("sentinel hash must be in the CCR store");
        serde_json::from_str(&raw).expect("stored payload is a JSON array")
    }

    // Regression tests for headroomlabs-ai/headroom#3650: scalar
    // (string/number/mixed) array crushers dropped items silently. They
    // must now emit a visible, retrievable CCR sentinel.

    #[test]
    fn string_array_drops_emit_retrievable_sentinel() {
        // The issue's repro shape: 120 short slugs.
        let items: Vec<Value> = (0..120).map(|i| json!(format!("r{i}"))).collect();
        let config = SmartCrusherConfig {
            enable_ccr_marker: true,
            ..Default::default()
        };
        let crusher = SmartCrusher::new(config);

        let kept = crush_array_values(&crusher, &items);
        // `kept` includes the trailing sentinel, so the crusher's drop
        // count is original minus the data items (all but the last).
        let dropped = items.len() - (kept.len() - 1);
        assert!(
            kept.len() < items.len(),
            "expected drops for a 120-item string array"
        );
        let sentinel = kept
            .last()
            .and_then(|v| v.as_str())
            .expect("last element is the string sentinel");
        assert!(
            sentinel.starts_with(&format!("… {dropped} more items ")),
            "sentinel shows the visible drop count, got: {sentinel}"
        );
        assert!(
            sentinel.contains("<<ccr:")
                && sentinel.ends_with(&format!("{dropped}_items_offloaded>>")),
            "sentinel carries a CCR marker, got: {sentinel}"
        );
        // The marker hash must retrieve the FULL original array.
        let stored = stored_original(&crusher, sentinel);
        assert_eq!(stored.len(), 120);
        assert_eq!(stored[119], json!("r119"));
    }

    #[test]
    fn string_array_sentinel_suppressed_when_marker_gate_off() {
        let items: Vec<Value> = (0..120).map(|i| json!(format!("r{i}"))).collect();
        let config = SmartCrusherConfig {
            enable_ccr_marker: false,
            ..Default::default()
        };
        let crusher = SmartCrusher::new(config);

        let kept = crush_array_values(&crusher, &items);
        assert!(
            !kept
                .iter()
                .any(|v| v.as_str().is_some_and(|s| s.contains("<<ccr:"))),
            "no sentinel when the marker gate is off"
        );
    }

    #[test]
    fn string_array_no_sentinel_when_nothing_dropped() {
        let items: Vec<Value> = (0..5).map(|i| json!(format!("r{i}"))).collect();
        let crusher = SmartCrusher::new(SmartCrusherConfig::default());

        let kept = crush_array_values(&crusher, &items);
        assert_eq!(kept.len(), items.len());
        assert!(
            !kept
                .iter()
                .any(|v| v.as_str().is_some_and(|s| s.contains("<<ccr:"))),
            "no sentinel when nothing was dropped"
        );
    }

    #[test]
    fn number_array_drops_emit_retrievable_sentinel() {
        let items: Vec<Value> = (0..120).map(|i| json!(i)).collect();
        let crusher = SmartCrusher::new(SmartCrusherConfig::default());

        let kept = crush_array_values(&crusher, &items);
        // `kept` includes the trailing sentinel, so the crusher's drop
        // count is original minus the data items (all but the last).
        let dropped = items.len() - (kept.len() - 1);
        assert!(
            kept.len() < items.len(),
            "expected drops for a 120-item number array"
        );
        let sentinel = kept
            .last()
            .and_then(|v| v.as_str())
            .expect("last element is the string sentinel");
        assert!(sentinel.starts_with(&format!("… {dropped} more items ")));
        let stored = stored_original(&crusher, sentinel);
        assert_eq!(stored.len(), 120);
    }

    #[test]
    fn mixed_array_drops_emit_single_sentinel() {
        let items: Vec<Value> = (0..120)
            .map(|i| {
                if i % 2 == 0 {
                    json!(format!("entry-{i}"))
                } else {
                    json!(i)
                }
            })
            .collect();
        let crusher = SmartCrusher::new(SmartCrusherConfig::default());

        let kept = crush_array_values(&crusher, &items);
        // `kept` includes the trailing sentinel, so the crusher's drop
        // count is original minus the data items (all but the last).
        let dropped = items.len() - (kept.len() - 1);
        assert!(
            kept.len() < items.len(),
            "expected drops for a 120-item mixed array"
        );
        let sentinels: Vec<&str> = kept
            .iter()
            .filter_map(|v| v.as_str())
            .filter(|s| s.contains("_items_offloaded>>"))
            .collect();
        assert_eq!(
            sentinels.len(),
            1,
            "exactly one sentinel, got {sentinels:?}"
        );
        assert!(sentinels[0].starts_with(&format!("… {dropped} more items ")));
        let stored = stored_original(&crusher, sentinels[0]);
        assert_eq!(stored.len(), 120);
    }

    #[test]
    fn default_crush_ignores_opt_in_prose_hook() {
        let crusher = SmartCrusher::new(SmartCrusherConfig::default());
        let input = serde_json::json!({
            "summary": (0..8)
                .map(|i| format!("Segment {i} keeps the default route stable."))
                .collect::<Vec<_>>()
                .join(" ")
        })
        .to_string();
        let result = crusher.crush(&input, "default route", 0.0);
        assert!(!result.strategy.contains("string_prose:"));
    }

    fn crusher() -> SmartCrusher {
        SmartCrusher::new(SmartCrusherConfig::default())
    }

    // ---------- execute_plan ----------

    #[test]
    fn execute_plan_empty_indices_returns_empty() {
        let c = crusher();
        let plan = CompressionPlan::default();
        let items: Vec<Value> = (0..5).map(|i| json!({"id": i})).collect();
        let result = c.execute_plan(&plan, &items);
        assert!(result.is_empty());
    }

    #[test]
    fn execute_plan_returns_items_in_sorted_index_order() {
        let c = crusher();
        let items: Vec<Value> = (0..10).map(|i| json!({"id": i})).collect();
        let plan = CompressionPlan {
            keep_indices: vec![5, 2, 8, 0],
            ..CompressionPlan::default()
        };
        let result = c.execute_plan(&plan, &items);
        assert_eq!(result.len(), 4);
        assert_eq!(result[0]["id"], 0);
        assert_eq!(result[1]["id"], 2);
        assert_eq!(result[2]["id"], 5);
        assert_eq!(result[3]["id"], 8);
    }

    #[test]
    fn execute_plan_skips_out_of_bounds() {
        let c = crusher();
        let items: Vec<Value> = (0..3).map(|i| json!({"id": i})).collect();
        let plan = CompressionPlan {
            keep_indices: vec![0, 5, 2],
            ..CompressionPlan::default()
        };
        let result = c.execute_plan(&plan, &items);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn execute_plan_factors_constants_when_enabled() {
        let cfg = SmartCrusherConfig {
            factor_out_constants: true,
            ..Default::default()
        };
        let c = SmartCrusher::new(cfg);
        let items: Vec<Value> = (0..4)
            .map(|i| json!({"id": i, "region": "us-west-2", "status": "ok"}))
            .collect();
        let mut constant_fields = std::collections::BTreeMap::new();
        constant_fields.insert("region".to_string(), json!("us-west-2"));
        constant_fields.insert("status".to_string(), json!("ok"));
        let plan = CompressionPlan {
            keep_indices: vec![0, 1, 2],
            constant_fields,
            ..CompressionPlan::default()
        };
        let result = c.execute_plan(&plan, &items);
        // Sentinel first, then 3 slim items.
        assert_eq!(result.len(), 4);
        assert_eq!(result[0]["_constant_fields"]["region"], "us-west-2");
        assert_eq!(result[0]["_constant_fields"]["status"], "ok");
        for item in &result[1..] {
            assert!(item.get("region").is_none());
            assert!(item.get("status").is_none());
            assert!(item.get("id").is_some());
        }
    }

    #[test]
    fn execute_plan_keeps_drifted_values_when_factoring() {
        // Defensive strip: an item whose value differs from the recorded
        // constant keeps its own value.
        let cfg = SmartCrusherConfig {
            factor_out_constants: true,
            ..Default::default()
        };
        let c = SmartCrusher::new(cfg);
        let items = vec![
            json!({"id": 0, "status": "ok"}),
            json!({"id": 1, "status": "FAILED"}),
        ];
        let mut constant_fields = std::collections::BTreeMap::new();
        constant_fields.insert("status".to_string(), json!("ok"));
        let plan = CompressionPlan {
            keep_indices: vec![0, 1],
            constant_fields,
            ..CompressionPlan::default()
        };
        let result = c.execute_plan(&plan, &items);
        assert_eq!(result.len(), 3);
        assert!(result[1].get("status").is_none()); // matched → stripped
        assert_eq!(result[2]["status"], "FAILED"); // drifted → kept
    }

    #[test]
    fn execute_plan_default_off_leaves_items_unchanged() {
        // factor_out_constants defaults to false: schema preserved even
        // when the plan carries constant_fields.
        let c = crusher();
        let items: Vec<Value> = (0..3).map(|i| json!({"id": i, "k": "v"})).collect();
        let mut constant_fields = std::collections::BTreeMap::new();
        constant_fields.insert("k".to_string(), json!("v"));
        let plan = CompressionPlan {
            keep_indices: vec![0, 1, 2],
            constant_fields,
            ..CompressionPlan::default()
        };
        let result = c.execute_plan(&plan, &items);
        assert_eq!(result.len(), 3);
        assert_eq!(result[0]["k"], "v");
    }

    // ---------- crush_array ----------

    #[test]
    fn crush_array_passthrough_when_below_adaptive_k() {
        let c = crusher();
        let items: Vec<Value> = (0..3).map(|i| json!({"id": i})).collect();
        let result = c.crush_array(&items, "", 1.0);
        assert_eq!(result.items.len(), 3);
        assert_eq!(result.strategy_info, "none:adaptive_at_limit");
        assert!(result.ccr_hash.is_none());
    }

    #[test]
    fn crush_array_skip_path_returns_original_items() {
        // 30 unique dict items with ID-like fields → analyzer should
        // detect "unique_entities_no_signal" and SKIP. Use the
        // no-compaction constructor so we exercise the lossy/skip
        // gate; the lossless path would otherwise short-circuit
        // because uniform-tabular input is the lossless sweet spot.
        let c = SmartCrusher::without_compaction(SmartCrusherConfig::default());
        let items: Vec<Value> = (0..30)
            .map(|i| json!({"id": i, "name": format!("user_{}", i)}))
            .collect();
        let result = c.crush_array(&items, "", 1.0);
        // skip path returns the original items unchanged.
        assert_eq!(result.items.len(), 30);
        assert!(
            result.strategy_info.starts_with("skip:"),
            "expected skip:..., got {}",
            result.strategy_info
        );
    }

    #[test]
    fn crush_array_low_uniqueness_compresses() {
        // 30 items with status=ok across all → low_uniqueness path
        // (crushable, smart_sample strategy).
        let c = crusher();
        let items: Vec<Value> = (0..30).map(|_| json!({"status": "ok"})).collect();
        let result = c.crush_array(&items, "", 1.0);
        assert!(result.items.len() <= 30, "should not exceed original count");
    }

    #[test]
    fn crush_array_keeps_error_items() {
        let c = crusher();
        let mut items: Vec<Value> = (0..30).map(|i| json!({"id": i, "status": "ok"})).collect();
        items.push(json!({"id": 30, "status": "error", "msg": "FATAL"}));
        let result = c.crush_array(&items, "", 1.0);
        // Whatever path is taken, the error item should survive.
        assert!(
            result
                .items
                .iter()
                .any(|item| { item.get("status").and_then(|v| v.as_str()) == Some("error") }),
            "error item must survive crush_array"
        );
    }

    // ---------- crush_mixed_array ----------

    #[test]
    fn crush_mixed_passthrough_at_threshold() {
        let c = crusher();
        let items: Vec<Value> = vec![
            json!(1),
            json!("two"),
            json!({"k": "v"}),
            json!([1, 2]),
            json!(null),
            json!(true),
            json!(3),
            json!("four"),
        ];
        let (result, strat) = c.crush_mixed_array(&items, "", 1.0);
        assert_eq!(result.len(), 8);
        assert_eq!(strat, "mixed:passthrough");
    }

    #[test]
    fn crush_mixed_groups_and_compresses_dicts() {
        let c = crusher();
        // 25 dicts (large group → gets crushed) + 5 strings (small group → all kept).
        let mut items: Vec<Value> = (0..25).map(|i| json!({"id": i, "status": "ok"})).collect();
        for i in 0..5 {
            items.push(json!(format!("string_{}", i)));
        }
        let (result, strat) = c.crush_mixed_array(&items, "", 1.0);
        assert!(strat.starts_with("mixed:adaptive("));
        // The 5 strings (small group) all survive.
        let str_count = result.iter().filter(|v| v.is_string()).count();
        assert_eq!(str_count, 5);
    }

    #[test]
    fn crush_mixed_keeps_lists_and_nulls_unchanged() {
        let c = crusher();
        let mut items: Vec<Value> = vec![json!([1, 2]); 6];
        items.extend(vec![json!(null); 6]);
        items.extend(vec![json!({"k": 1}); 10]);
        let (result, _strat) = c.crush_mixed_array(&items, "", 1.0);
        // Lists and nulls (not dict/str/number) → fall through to "keep all".
        let list_count = result.iter().filter(|v| v.is_array()).count();
        let null_count = result.iter().filter(|v| v.is_null()).count();
        assert_eq!(list_count, 6);
        assert_eq!(null_count, 6);
    }

    #[test]
    fn crusher_construction_default() {
        let c = SmartCrusher::new(SmartCrusherConfig::default());
        assert_eq!(c.config.max_items_after_crush, 15);
    }

    // ---------- object key preservation (#3650 / #3697) ----------
    //
    // Object fields are independent named properties, not interchangeable
    // sampled records, so no object key may be dropped: the object path
    // emits no CCR retrieval marker, and dropping a key there would make
    // the value unrecoverable. These guard the invariant explicitly, so
    // it does not rest on the mere absence of key-dropping code.

    /// Wide object above every historical key-selection gate: >= 5 keys,
    /// long string values, a nested dict, nulls, booleans, empty arrays.
    /// `expensive_index` places the nested dict at begin / middle / end,
    /// since boundary/stride selection used to drop the middle one.
    fn wide_object(expensive_index: usize) -> Value {
        let n = 15;
        let expensive_index = expensive_index.min(n - 1);
        let mut obj = serde_json::Map::new();
        for i in 0..n {
            if i == expensive_index {
                obj.insert(
                    format!("expensive_{i}"),
                    json!({
                        "nested": {"label": format!("nested-{i}"), "note": "x".repeat(120)},
                        "items": [],
                        "ok": true,
                        "missing": null
                    }),
                );
            } else {
                obj.insert(
                    format!("field_{i:02}"),
                    json!(format!(
                        "this is a relatively long value string for entry number {i} with content"
                    )),
                );
            }
        }
        obj.insert("flag".to_string(), json!(false));
        obj.insert("empty".to_string(), json!([]));
        obj.insert("nada".to_string(), json!(null));
        obj.insert(
            "msg1".to_string(),
            json!(format!("FATAL: {}", "x".repeat(200))),
        );
        obj.insert("tiny".to_string(), json!(1));
        Value::Object(obj)
    }

    fn assert_every_key_round_trips(value: &Value, config: SmartCrusherConfig) {
        let input = serde_json::to_string(value).expect("serialize");
        let result = SmartCrusher::new(config).crush(&input, "", 1.0);
        let out: Value = serde_json::from_str(&result.compressed)
            .unwrap_or_else(|e| panic!("output is not JSON ({e}): {}", result.compressed));
        assert_eq!(
            &out, value,
            "object keys must survive the crush path untouched"
        );
        let (expected, got) = (
            value.as_object().expect("object"),
            out.as_object().expect("object"),
        );
        assert_eq!(got.len(), expected.len(), "key count changed");
        for (k, v) in expected {
            assert_eq!(got.get(k), Some(v), "key {k} was dropped or altered");
        }
        assert!(
            !result.strategy.contains("object:"),
            "no object-level crush strategy may be reported: {}",
            result.strategy
        );
    }

    #[test]
    fn crush_object_keeps_every_key_for_five_key_object() {
        // Exactly at the old `min_items_to_analyze` gate: the smallest
        // object the removed second pass used to touch.
        let mut obj = serde_json::Map::new();
        for i in 0..5 {
            obj.insert(
                format!("k{i}"),
                json!(format!("value number {i} for the five key object")),
            );
        }
        assert_every_key_round_trips(&Value::Object(obj), SmartCrusherConfig::default());
    }

    #[test]
    fn crush_object_keeps_every_key_for_wide_mixed_object() {
        for expensive_index in [0, 7, 14] {
            assert_every_key_round_trips(
                &wide_object(expensive_index),
                SmartCrusherConfig::default(),
            );
            assert_every_key_round_trips(
                &wide_object(expensive_index),
                SmartCrusherConfig {
                    lossless_only: true,
                    ..SmartCrusherConfig::default()
                },
            );
        }
    }

    #[test]
    fn crush_object_keeps_every_key_when_nested_arrays_compact() {
        // The behaviour this refactor relies on: recursing into object VALUES
        // still compacts a nested array, and the enclosing key survives that
        // compaction. The array has to actually shrink for the test to mean
        // anything -- an all-scalar object would pass even if recursion were
        // removed from the object branch, which is the whole thing being
        // guarded here.
        let mut obj = serde_json::Map::new();
        for i in 0..40 {
            obj.insert(
                format!("k{i:02}"),
                json!(format!(
                    "long description for entry {i}, above the small-value floor"
                )),
            );
        }
        let rows: Vec<Value> = (0..100)
            .map(|i| {
                json!({
                    "id": i,
                    "name": format!("row-{i}"),
                    "status": if i % 3 == 0 { "error" } else { "ok" },
                    "detail": format!("detail text for row {i} padded out a bit"),
                })
            })
            .collect();
        let row_count = rows.len();
        obj.insert("records".to_string(), Value::Array(rows));

        let value = Value::Object(obj);
        let input = serde_json::to_string(&value).expect("serialize");
        let result = crusher().crush(&input, "", 1.0);
        let out: Value = serde_json::from_str(&result.compressed).expect("valid JSON out");
        let got = out.as_object().expect("object out");

        assert_eq!(got.len(), 41, "all 40 scalar keys + `records` must survive");
        for k in value.as_object().unwrap().keys() {
            assert!(got.contains_key(k), "dropped key {k}");
        }

        // The nested array took a compaction path...
        assert!(
            result.was_modified,
            "nested array should have been compacted; strategy={} out={}",
            result.strategy, result.compressed
        );
        let compacted = got.get("records").expect("`records` key survived");
        assert_ne!(
            compacted,
            value.as_object().unwrap().get("records").unwrap(),
            "`records` should have been transformed, not passed through verbatim"
        );
        // ...and shrank, while its enclosing key stayed put.
        if let Some(arr) = compacted.as_array() {
            assert!(
                arr.len() < row_count,
                "compacted array should hold fewer than {row_count} items, got {}",
                arr.len()
            );
        }
    }

    // ---------- top-level crush ----------

    #[test]
    fn crush_non_json_passes_through_unchanged() {
        let c = crusher();
        let result = c.crush("not json at all", "", 1.0);
        assert!(!result.was_modified);
        assert_eq!(result.compressed, "not json at all");
        assert_eq!(result.strategy, "passthrough");
    }

    #[test]
    fn crush_scalar_json_passes_through() {
        let c = crusher();
        let result = c.crush("42", "", 1.0);
        // A scalar is not crushable; should round-trip unchanged.
        assert_eq!(result.compressed, "42");
        assert!(!result.was_modified);
    }

    #[test]
    fn crush_small_array_passes_through() {
        let c = crusher();
        // Compact-form input matches the compact serializer output, so
        // the array is not "modified" even though it round-trips
        // through parse → serialize. (The spaced form `[1, 2, 3]`
        // would mark `was_modified=true` because the compact
        // serializer rewrites it to `[1,2,3]`.)
        let result = c.crush(r#"[1,2,3]"#, "", 1.0);
        // Below min_items_to_analyze=5 → no crushing of the structure.
        assert!(!result.was_modified);
        assert_eq!(result.compressed, "[1,2,3]");
    }

    #[test]
    fn crush_dict_array_crushes_when_low_uniqueness() {
        // The public `crush()` API serializes back to JSON; the
        // lossless-path output (a compacted string) is exposed via
        // `crush_array().compacted` rather than being substituted into
        // the JSON re-serialization. So we exercise the lossy path
        // here via `without_compaction()` to validate the original
        // intent: low-uniqueness dicts compress via row-dropping.
        let c = SmartCrusher::without_compaction(SmartCrusherConfig::default());
        let mut input = String::from("[");
        for i in 0..30 {
            if i > 0 {
                input.push(',');
            }
            input.push_str(r#"{"status":"ok"}"#);
        }
        input.push(']');
        let result = c.crush(&input, "", 1.0);
        assert!(
            result.was_modified,
            "30 identical dicts should compress (low_uniqueness_safe_to_sample)"
        );
        assert_ne!(result.strategy, "passthrough");
    }

    #[test]
    fn crush_serializes_changed_objects_with_python_safe_format() {
        let c = crusher();
        // When descendants change, SmartCrusher re-serializes with
        // Python's `safe_json_dumps`: compact separators `(",", ":")`
        // + `ensure_ascii=False`. Unchanged objects keep original
        // bytes instead of being rewritten.
        let mut inner = String::from("[");
        for i in 0..30 {
            if i > 0 {
                inner.push(',');
            }
            inner.push_str(r#"{"status": "ok"}"#);
        }
        inner.push(']');
        let input = format!(r#"{{"a": 1, "data": {inner}}}"#);
        let result = c.crush(&input, "", 1.0);
        assert!(
            result.was_modified,
            "nested compressible array must trigger serialization"
        );
        assert!(
            result.compressed.contains(r#""a":1"#),
            "safe_json_dumps emits compact `:`; got {}",
            result.compressed
        );
        assert!(
            !result.compressed.contains(": "),
            "changed output must not keep spaced separators: {}",
            result.compressed
        );
        assert_ne!(result.strategy, "passthrough");
    }

    #[test]
    fn crush_unchanged_values_preserve_original_bytes() {
        let c = crusher();
        let cases = [
            r#"{"cafe":"caf\u00e9","n":1.0,"ok":true}"#,
            r#"{ "cafe": "caf\u00e9", "n": 1.0, "ok": true }"#,
            " \n{\n \"cafe\": \"caf\\u00e9\", \"n\": 1.0\n}\n\t",
            r#"[ "\u0061", 1.0, { "ok": true } ]"#,
            " \t\"caf\\u00e9\"\r\n ",
            " \n1.0e+03\t ",
            " \tnull\r\n ",
        ];
        for input in cases {
            let result = c.crush(input, "", 1.0);
            assert_eq!(
                result.compressed, input,
                "passthrough must preserve the original representation"
            );
            assert!(!result.was_modified);
            assert_eq!(result.strategy, "passthrough");
            assert!(
                !result.compressed.contains("<<ccr:"),
                "unchanged values must not invent CCR retrieval markers"
            );
        }
    }

    #[test]
    fn crush_unchanged_analyzed_values_do_not_report_compression() {
        let c = SmartCrusher::without_compaction(SmartCrusherConfig::default());
        let rows: Vec<Value> = (0..15)
            .map(|i| json!({"i": i, "kind": "deep", "v": format!("x{i}")}))
            .collect();
        let nested = serde_json::to_string_pretty(&json!({"a": {"b": {"events": rows}}}))
            .expect("valid nested JSON");
        for input in ["[null, true, false, null, true, false, null]", &nested] {
            let result = c.crush(input, "", 1.0);
            assert_eq!(result.compressed, input);
            assert!(!result.was_modified);
        }
    }

    #[test]
    fn crush_recurses_into_nested_arrays() {
        let c = crusher();
        // Top-level dict with a nested array of 30 identical items.
        // The inner array should compress (low_uniqueness path).
        // Sibling fields stay even though the array is rewritten.
        let mut inner = String::from("[");
        for i in 0..30 {
            if i > 0 {
                inner.push(',');
            }
            inner.push_str(r#"{"status":"ok"}"#);
        }
        inner.push(']');
        let input =
            format!(r#"{{"label":"keep","data":{inner},"empty":[],"flag":false,"missing":null}}"#);
        let result = c.crush(&input, "", 1.0);
        assert!(
            result.was_modified,
            "nested compressible array must be crushed even inside a wrapper object"
        );
        let parsed: Value = serde_json::from_str(&result.compressed).expect("output is JSON");
        assert_eq!(parsed["label"], "keep");
        assert_eq!(parsed["empty"], json!([]));
        assert_eq!(parsed["flag"], false);
        assert_eq!(parsed["missing"], Value::Null);
        assert!(
            parsed.get("data").is_some(),
            "enclosing array property must survive"
        );
    }

    #[test]
    fn crush_recurses_into_object_arrays_at_adaptive_limit() {
        let c = crusher();
        let description =
            "Curated collection of business tables covering customer, product, ".repeat(12);

        for n in 5..=8 {
            let rows: Vec<Value> = (0..n)
                .map(|i| {
                    json!({
                        "name": format!("domain_{i}"),
                        "description": description,
                        "tables": 12 + i,
                        "owner": "data-platform"
                    })
                })
                .collect();
            let about: serde_json::Map<String, Value> = (0..40)
                .map(|i| (format!("note_{i}"), json!("a short note. ".repeat(17))))
                .collect();
            let input = json!({"domains": rows, "about": about}).to_string();
            let result = c.crush(&input, "list the available domains", 1.0);

            assert!(
                result.strategy.contains("string_ccr:"),
                "n={n} should recurse into rows at the adaptive limit: strategy={} output={}",
                result.strategy,
                result.compressed
            );
            assert!(
                result.compressed.contains("<<ccr:"),
                "n={n} should offload long row strings: {}",
                result.compressed
            );
        }
    }

    /// Issue #3634 MCP `saga-mcp_task_get` payload (813 bytes, original
    /// key order, tags encoded as a JSON string).
    const MCP_TASK_GET_JSON: &str = r#"{"id":79,"epic_id":9,"title":"test","description":null,"status":"done","priority":"medium","sort_order":0,"assigned_to":null,"estimated_hours":null,"actual_hours":null,"due_date":null,"source_ref":null,"metadata":"{}","created_at":"2026-09-15 20:32:06","updated_at":"2026-09-16 11:59:27","description_locked":0,"is_deleted":0,"deleted_at":null,"deleted_by":null,"delete_reason":null,"epic_name":"latency-routing","tags":"[\"cherry-pick\",\"dedicated branch\"]","subtasks":[{"id":163,"task_id":79,"title":"test2","status":"todo","sort_order":1,"created_at":"2026-09-15 20:32:13","updated_at":"2026-09-16 14:02:26"},{"id":165,"task_id":79,"title":"test4","status":"todo","sort_order":2,"created_at":"2026-09-15 20:38:47","updated_at":"2026-09-17 20:29:04"}],"notes":[],"comments":[],"depends_on":[],"dependents":[]}"#;

    #[test]
    fn crush_preserves_mcp_task_object_fields() {
        let c = crusher();
        let result = c.crush(MCP_TASK_GET_JSON, "", 1.0);
        assert_eq!(
            result.compressed, MCP_TASK_GET_JSON,
            "compact unchanged object must stay byte-identical"
        );
        assert!(!result.was_modified);
        assert_eq!(result.strategy, "passthrough");
        assert!(
            !result.strategy.contains("adaptive"),
            "must not report a key-drop strategy: {}",
            result.strategy
        );
        assert!(
            !result.compressed.contains("<<ccr:"),
            "must not invent a CCR marker"
        );
        let parsed: Value = serde_json::from_str(&result.compressed).expect("output is JSON");
        assert_eq!(parsed["tags"], "[\"cherry-pick\",\"dedicated branch\"]");
        let subtasks = parsed["subtasks"].as_array().expect("subtasks array");
        assert_eq!(subtasks.len(), 2);
        assert_eq!(subtasks[0]["title"], "test2");
        assert_eq!(subtasks[1]["title"], "test4");
        assert_eq!(parsed["description"], Value::Null);
        assert_eq!(parsed["notes"], json!([]));
    }

    #[test]
    fn nested_array_offload_keeps_enclosing_object_keys() {
        // Force the lossy row-drop path so CCR offload fires. The
        // enclosing object must keep every sibling field, and the
        // stored payload must round-trip as the original rows.
        let cfg = SmartCrusherConfig {
            lossless_min_savings_ratio: 0.99,
            ..SmartCrusherConfig::default()
        };
        let c = SmartCrusher::new(cfg);
        let rows: Vec<Value> = (0..50).map(|_| json!({"status": "ok"})).collect();
        let doc = json!({
            "keep_me": "sibling",
            "rows": rows,
            "also_keep": null,
            "flag": true,
            "empty": []
        });
        let content = serde_json::to_string(&doc).unwrap();
        let result = c.crush(&content, "", 1.0);
        assert!(result.was_modified, "lossy nested array should compress");
        assert_ne!(result.strategy, "passthrough");
        let parsed: Value = serde_json::from_str(&result.compressed).expect("output is JSON");
        assert_eq!(parsed["keep_me"], "sibling");
        assert_eq!(parsed["also_keep"], Value::Null);
        assert_eq!(parsed["flag"], true);
        assert_eq!(parsed["empty"], json!([]));
        assert!(
            parsed.get("rows").is_some(),
            "enclosing array property must survive"
        );
        assert!(
            result.compressed.contains("<<ccr:"),
            "offload must emit a CCR marker: {}",
            result.compressed
        );
        let marker_at = result
            .compressed
            .find("<<ccr:")
            .expect("CCR marker present");
        let hash = &result.compressed[marker_at + 6..marker_at + 18];
        let stored = c
            .ccr_store()
            .expect("default crusher has a store")
            .get(hash)
            .expect("offloaded rows are retrievable");
        let recovered: Value = serde_json::from_str(&stored).expect("stored JSON");
        assert_eq!(recovered, Value::Array(rows));
    }

    #[test]
    fn query_named_row_survives_lossy_crush() {
        // An issue list where every 4th title is a bug report: the error
        // rows alone fill the lossy budget, and the row the question names
        // by number (index 81, past the first/last anchors) must be kept
        // rather than cut by position.
        let c = SmartCrusher::without_compaction(SmartCrusherConfig::default());
        let items: Vec<Value> = (0..100)
            .map(|i| {
                let title = if i % 4 == 0 {
                    format!("[BUG] request failed in module {}", i % 7)
                } else {
                    format!("Add option for module {}", i % 7)
                };
                json!({
                    "number": if i == 81 { 4475 } else { 4300 + 2 * i },
                    "title": title,
                    "state": if i % 3 == 0 { "OPEN" } else { "CLOSED" },
                })
            })
            .collect();
        let result = c.crush_array(&items, "Who opened issue #4475?", 1.0);
        assert!(
            result.items.iter().any(|it| it["number"] == json!(4475)),
            "issue 4475 was dropped: {}",
            result.strategy_info
        );
    }

    #[test]
    fn crusher_with_custom_scorer() {
        use crate::relevance::BM25Scorer;
        let c = SmartCrusher::with_scorer(
            SmartCrusherConfig::default(),
            Box::new(BM25Scorer::default()),
        );
        // Sanity: crushing still works with a swapped scorer.
        let items: Vec<Value> = (0..30).map(|_| json!({"status": "ok"})).collect();
        let result = c.crush_array(&items, "anything", 1.0);
        assert!(result.items.len() <= 30);
    }

    // ---------- Stage 3c.2 PR4: lossless-first default with threshold + CCR-Dropped ----------

    #[test]
    fn without_compaction_yields_none_compacted_field() {
        // The opt-out constructor preserves pre-PR4 lossy-only path.
        // No lossless attempt → compacted/compaction_kind always None.
        let c = SmartCrusher::without_compaction(SmartCrusherConfig::default());
        let items: Vec<Value> = (0..30).map(|_| json!({"status": "ok"})).collect();
        let result = c.crush_array(&items, "", 1.0);
        assert!(result.compacted.is_none());
        assert!(result.compaction_kind.is_none());
    }

    #[test]
    fn lossless_wins_when_savings_above_threshold() {
        // 50 uniform tabular dicts → CSV+schema compaction shrinks
        // the input dramatically (well above the 0.30 default).
        // Default `SmartCrusher::new()` should pick lossless.
        let c = crusher();
        let items: Vec<Value> = (0..50)
            .map(|i| json!({"id": i, "name": format!("u_{i}"), "status": "ok"}))
            .collect();
        let result = c.crush_array(&items, "", 1.0);
        let compacted = result.compacted.expect("compacted should be set");
        assert!(compacted.starts_with("[50]{"), "got: {compacted}");
        assert_eq!(result.compaction_kind, Some("table"));
        assert!(
            result.strategy_info.starts_with("lossless:table"),
            "got: {}",
            result.strategy_info
        );
        // Lossless = nothing dropped → no CCR retrieval needed.
        assert!(result.ccr_hash.is_none());
        // items preserved (full original).
        assert_eq!(result.items.len(), 50);
    }

    #[test]
    fn interleaved_rows_ship_as_lossless_buckets_that_keep_their_order() {
        // Interleaved kinds bucket by `kind`. The render records each row's
        // bucket in `__order:`, so it decodes back to the input order and
        // may go out as lossless.
        let c = crusher();
        let items: Vec<Value> = (0..40)
            .map(|i| {
                if i % 2 == 0 {
                    json!({"kind": "a", "id": i, "alpha": i})
                } else {
                    json!({"kind": "b", "id": i, "beta": format!("b{i}"), "gamma": i})
                }
            })
            .collect();
        let result = c.crush_array(&items, "", 1.0);
        assert_eq!(result.strategy_info, "lossless:buckets");
        let text = result.compacted.expect("buckets ship");
        assert!(super::super::compaction::decodes_to(&text, &items));
    }

    #[test]
    fn serde_private_keys_in_the_input_are_left_alone() {
        // serde_json (arbitrary_precision) parses this object as the number
        // 1, so any rewrite of the parsed value would drop the object.
        let rows: Vec<String> = (0..50)
            .map(|i| format!(r#"{{"id":{i},"v":{{"$serde_json::private::Number":"1"}}}}"#))
            .collect();
        let text = format!("[{}]", rows.join(","));
        let result = crusher().crush(&text, "", 1.0);
        assert!(!result.was_modified, "{}", result.strategy);
        assert_eq!(result.compressed, text);
    }

    #[test]
    fn json_with_an_escaped_serde_private_key_is_left_alone() {
        // `\u0024` is `$`: the parser decodes the key before serde_json
        // sees it, so this object, too, would become the number 1.
        let rows: Vec<String> = (0..50)
            .map(|i| {
                let kind = if i % 2 == 0 { "a" } else { "b" };
                format!(
                    r#"{{"id":{i},"kind":"{kind}","v":{{"\u0024serde_json::private::Number":"1"}}}}"#
                )
            })
            .collect();
        let text = format!("[{}]", rows.join(","));
        let result = crusher().crush(&text, "", 1.0);
        assert!(!result.was_modified, "{}", result.strategy);
        assert_eq!(result.compressed, text);
    }

    #[test]
    fn json_with_a_repeated_key_is_left_alone() {
        // `Value` keeps only the last "note"; a table of it would drop the
        // first one with no marker.
        let rows: Vec<String> = (0..50)
            .map(|i| format!(r#"{{"id":{i},"note":"old {i}","status":"ok","note":"new {i}"}}"#))
            .collect();
        let text = format!("[{}]", rows.join(","));
        let result = crusher().crush(&text, "", 1.0);
        assert!(!result.was_modified, "{}", result.strategy);
        assert_eq!(result.compressed, text);
    }

    #[test]
    fn embedded_json_with_a_repeated_key_is_left_alone() {
        let rows: Vec<String> = (0..50)
            .map(|i| format!(r#"{{"id":{i},"note":"old {i}","status":"ok","note":"new {i}"}}"#))
            .collect();
        let inner = format!("[{}]", rows.join(","));
        let text = serde_json::to_string(&json!({ "payload": inner })).unwrap();
        let result = crusher().crush(&text, "", 1.0);
        assert!(
            result.compressed.contains(r#"old 7"#),
            "{}",
            result.compressed
        );
    }

    /// Rows whose `blob` cell is opaque, plus the crusher (with a store)
    /// that crushed them; `extra` adds a field to every row.
    fn crush_blobs(extra: Option<(&str, Value)>) -> (SmartCrusher, CrushArrayResult) {
        let rows: Vec<Value> = (0..10)
            .map(|i| {
                let mut row = json!({"line": i, "blob": format!("{i}{}", "x".repeat(300))});
                if let Some((k, v)) = &extra {
                    row[*k] = v.clone();
                }
                row
            })
            .collect();
        let crusher = SmartCrusher::new(SmartCrusherConfig {
            lossless_min_savings_ratio: 0.0,
            ..SmartCrusherConfig::default()
        });
        let result = crusher.crush_array(&rows, "", 1.0);
        (crusher, result)
    }

    fn marker_hashes(text: &str) -> Vec<String> {
        text.split("<<ccr:")
            .skip(1)
            .filter_map(|m| m.split(',').next().map(str::to_string))
            .collect()
    }

    #[test]
    fn opaque_blobs_are_stored_only_when_the_table_ships() {
        let (crusher, shipped) = crush_blobs(None);
        let table = shipped.compacted.expect("table ships at ratio 0.0");
        let hashes = marker_hashes(&table);
        assert_eq!(hashes.len(), 10, "{table}");
        let store = crusher.ccr_store().unwrap();
        assert!(hashes.iter().all(|h| store.get(h).is_some()));

        // A dotted key fails the decode check: the table is rejected and
        // none of its blobs may stay behind in the store.
        let (crusher, rejected) = crush_blobs(Some(("a.b", json!(1))));
        assert!(rejected.compacted.is_none());
        let store = crusher.ccr_store().unwrap();
        assert!(hashes.iter().all(|h| store.get(h).is_none()));
    }

    #[test]
    fn a_render_never_ships_markers_the_store_cannot_hold() {
        // Ten distinct blobs, a store that holds four: shipping the table
        // would leave six markers that nothing can resolve.
        use crate::ccr::{InMemoryCcrStore, DEFAULT_TTL};
        let rows: Vec<Value> = (0..10)
            .map(|i| json!({"line": i, "blob": format!("{i}{}", "x".repeat(300))}))
            .collect();
        let mut crusher = SmartCrusher::new(SmartCrusherConfig {
            lossless_min_savings_ratio: 0.0,
            ..SmartCrusherConfig::default()
        });
        let store: Arc<dyn CcrStore> =
            Arc::new(InMemoryCcrStore::with_capacity_and_ttl(4, DEFAULT_TTL));
        crusher.ccr_store = Some(store.clone());
        let result = crusher.crush_array(&rows, "", 1.0);
        assert!(
            !result.strategy_info.starts_with("ccr_backed:"),
            "{}",
            result.strategy_info
        );
        // The lossy fallback's own `<<ccr:HASH N_rows_offloaded>>` is
        // stored by the runtime, not here; only the render's blobs are.
        if let Some(text) = &result.compacted {
            for hash in referenced_hashes(text) {
                assert!(store.get(&hash).is_some(), "dead marker {hash} in {text}");
            }
        }
    }

    #[test]
    fn blobs_of_a_column_settled_back_to_json_are_not_stored() {
        // `rec` mixes arrays of records holding blobs with an empty array,
        // so it stays a json column and its blobs stay inline; the blobs
        // staged while trying it as a table must not reach the store.
        let rows: Vec<Value> = (0..12)
            .map(|i| {
                let rec = if i == 0 {
                    json!([])
                } else {
                    json!([{"k": 1, "blob": format!("{i}{}", "y".repeat(300))},
                           {"k": 2, "blob": format!("{i}{}", "z".repeat(300))}])
                };
                json!({"id": i, "status": "ok", "rec": rec})
            })
            .collect();
        let crusher = SmartCrusher::new(SmartCrusherConfig {
            lossless_min_savings_ratio: 0.0,
            ..SmartCrusherConfig::default()
        });
        let result = crusher.crush_array(&rows, "", 1.0);
        let table = result.compacted.expect("the table ships");
        assert!(
            table.contains(&"y".repeat(300)),
            "blobs stay inline: {table}"
        );
        let referenced: std::collections::HashSet<String> =
            marker_hashes(&table).into_iter().collect();
        assert_eq!(
            crusher.ccr_store().unwrap().len(),
            referenced.len(),
            "{table}"
        );
    }

    /// Blob hashes a render references, as `<<ccr:HASH,...>>` text
    /// markers or as structured `{"_ccr": HASH}` cells (json formatter).
    fn referenced_hashes(text: &str) -> Vec<String> {
        ccr_references(text).map(str::to_string).collect()
    }

    #[test]
    fn every_blob_a_structured_render_references_is_stored() {
        for format in ["json", "markdown-kv"] {
            let rows: Vec<Value> = (0..12)
                .map(|i| {
                    json!({"id": i, "status": "ok",
                           "blob": format!("{i}{}", "x".repeat(300)),
                           "rec": [{"k": 1, "blob": format!("{i}{}", "y".repeat(300))},
                                   {"k": 2, "blob": format!("{i}{}", "z".repeat(300))}]})
                })
                .collect();
            let crusher = SmartCrusher::with_compaction_format(
                SmartCrusherConfig {
                    lossless_min_savings_ratio: 0.0,
                    ..SmartCrusherConfig::default()
                },
                format,
            )
            .unwrap();
            let result = crusher.crush_array(&rows, "", 1.0);
            let text = result.compacted.expect("the render ships");
            let hashes = referenced_hashes(&text);
            assert!(!hashes.is_empty(), "{format}: {text}");
            let store = crusher.ccr_store().unwrap();
            for hash in hashes {
                assert!(store.get(&hash).is_some(), "{format}: dead {hash}");
            }
        }
    }

    #[test]
    fn marker_text_in_a_quoted_cell_is_data_not_a_reference() {
        let rows: Vec<Value> = (0..10)
            .map(|i| {
                json!({"line": i, "blob": format!("{i}{}", "x".repeat(300)),
                       "note": "Previous result: <<ccr:deadbeefcafe,string,300B>>"})
            })
            .collect();
        let crusher = SmartCrusher::new(SmartCrusherConfig {
            lossless_min_savings_ratio: 0.0,
            ..SmartCrusherConfig::default()
        });
        let result = crusher.crush_array(&rows, "", 1.0);
        assert!(
            result.strategy_info.starts_with("ccr_backed:"),
            "{}",
            result.strategy_info
        );
        let store = crusher.ccr_store().unwrap();
        assert_eq!(store.len(), 10, "only the ten real blobs are stored");
    }

    #[test]
    fn a_render_that_fits_is_admitted_whatever_the_store_holds() {
        // FIFO stores of capacity n, already full with the blobs a render
        // needs at the oldest end: re-storing them does not move them, so
        // the render's new blobs evict them unless commit puts them back.
        use crate::ccr::{InMemoryCcrStore, DEFAULT_TTL};
        let cases: [(usize, &[&str], &[&str]); 3] = [
            (2, &["a1", "b1"], &["a1", "c1"]),
            (3, &["a1", "b1", "f1"], &["a1", "b1", "c1"]),
            (3, &["f1", "a1", "b1"], &["a1", "c1", "d1"]),
        ];
        for (capacity, held, wanted) in cases {
            let store = InMemoryCcrStore::with_capacity_and_ttl(capacity, DEFAULT_TTL);
            held.iter().for_each(|h| store.put(h, "old"));
            let staged = StagedCcrWrites::default();
            wanted.iter().for_each(|h| staged.put(h, "new"));
            assert!(
                staged.commit(&store, &wanted.iter().copied().collect()),
                "{held:?} + {wanted:?} at capacity {capacity}"
            );
            assert!(wanted.iter().all(|h| store.get(h).is_some()));
        }
    }

    #[test]
    fn sibling_tables_never_ship_markers_their_combined_blobs_evicted() {
        // Each field's ten blobs fit the fifteen-entry store, but not both:
        // the second table's commit evicts five of the first one's.
        use crate::ccr::{InMemoryCcrStore, DEFAULT_TTL};
        let field = |name: &str| -> Vec<Value> {
            (0..10)
                .map(|i| json!({"line": i, "blob": format!("{name}{i}{}", "x".repeat(300))}))
                .collect()
        };
        let mut crusher = SmartCrusher::new(SmartCrusherConfig {
            lossless_min_savings_ratio: 0.0,
            ..SmartCrusherConfig::default()
        });
        let store: Arc<dyn CcrStore> =
            Arc::new(InMemoryCcrStore::with_capacity_and_ttl(15, DEFAULT_TTL));
        crusher.ccr_store = Some(store.clone());

        let one = json!({"before": field("before")}).to_string();
        assert!(crusher.crush(&one, "", 1.0).was_modified, "one table ships");

        let both = json!({"before": field("b"), "after": field("a")}).to_string();
        let result = crusher.crush(&both, "", 1.0);
        let out: Value = serde_json::from_str(&result.compressed).unwrap();
        for table in out.as_object().unwrap().values().filter_map(Value::as_str) {
            for hash in referenced_hashes(table) {
                assert!(store.get(&hash).is_some(), "dead marker {hash}");
            }
        }
    }

    #[test]
    fn a_hash_quoted_as_plain_text_does_not_vouch_for_an_evicted_marker() {
        // Same eviction as above, but the input also quotes every blob
        // hash as ordinary text: that is not a reference the input held,
        // so the evicted markers must still be caught.
        use crate::ccr::{InMemoryCcrStore, DEFAULT_TTL};
        let field = |name: &str| -> Vec<Value> {
            (0..10)
                .map(|i| json!({"line": i, "blob": format!("{name}{i}{}", "x".repeat(300))}))
                .collect()
        };
        // Enough visible text that the blobs are under half the document.
        let about: serde_json::Map<String, Value> = (0..40)
            .map(|i| (format!("note_{i}"), json!("a short note. ".repeat(17))))
            .collect();
        let both = json!({"before": field("b"), "after": field("a"), "about": about});
        let config = || SmartCrusherConfig {
            lossless_min_savings_ratio: 0.0,
            ..SmartCrusherConfig::default()
        };
        let roomy = SmartCrusher::new(config());
        let learned = roomy.crush(&both.to_string(), "", 1.0).compressed;
        let hashes = referenced_hashes(&learned);
        assert_eq!(hashes.len(), 20, "{learned}");

        let mut crusher = SmartCrusher::new(config());
        let store: Arc<dyn CcrStore> =
            Arc::new(InMemoryCcrStore::with_capacity_and_ttl(15, DEFAULT_TTL));
        crusher.ccr_store = Some(store.clone());
        let mut input = both;
        input["note"] = json!(hashes.join(" "));
        let result = crusher.crush(&input.to_string(), "", 1.0);
        let out: Value = serde_json::from_str(&result.compressed).unwrap();
        for table in ["before", "after"].iter().filter_map(|k| out[k].as_str()) {
            for hash in referenced_hashes(table) {
                assert!(store.get(&hash).is_some(), "dead marker {hash}");
            }
        }
    }

    #[test]
    fn a_nan_minimum_savings_ratio_never_admits_a_render() {
        let rows: Vec<Value> = (0..50)
            .map(|i| json!({"id": i, "status": "ok", "level": "info"}))
            .collect();
        let crusher = SmartCrusher::new(SmartCrusherConfig {
            lossless_min_savings_ratio: f64::NAN,
            ..SmartCrusherConfig::default()
        });
        let result = crusher.crush_array(&rows, "", 1.0);
        assert!(result.compacted.is_none(), "{}", result.strategy_info);
    }

    #[test]
    fn a_staged_blob_repeated_across_rows_is_held_once() {
        let staged = StagedCcrWrites::default();
        for _ in 0..3 {
            staged.put("h", "payload");
        }
        assert_eq!(staged.len(), 1);
    }

    #[test]
    fn lossy_falls_through_when_savings_below_threshold() {
        // Force the threshold high enough that even tabular savings
        // can't satisfy it → lossy path runs → CCR-Dropped fires.
        // Use low-uniqueness items so the analyzer is willing to
        // crush (unique id+name per row would trip the
        // "unique_entities_no_signal" skip gate instead).
        let cfg = SmartCrusherConfig {
            lossless_min_savings_ratio: 0.99,
            ..Default::default()
        };
        let c = SmartCrusher::new(cfg);
        let items: Vec<Value> = (0..50).map(|_| json!({"status": "ok"})).collect();
        let result = c.crush_array(&items, "", 1.0);
        // Lossless declined → no compacted output.
        assert!(result.compacted.is_none());
        // Lossy ran → rows dropped.
        assert!(
            result.items.len() < 50,
            "expected lossy drop, got {} items",
            result.items.len()
        );
        // CCR hash populated for retrieval.
        let h = result.ccr_hash.expect("ccr_hash populated on drop");
        assert_eq!(h.len(), 12);
        // Marker visible in dropped_summary.
        assert!(
            result.dropped_summary.contains(&format!("<<ccr:{h}")),
            "got: {}",
            result.dropped_summary
        );
        assert!(result.dropped_summary.contains("rows_offloaded"));
    }

    #[test]
    fn ccr_hash_is_deterministic() {
        // Same input → same hash, so the runtime cache key is stable.
        let cfg = SmartCrusherConfig {
            lossless_min_savings_ratio: 0.99, // force lossy path
            ..Default::default()
        };
        let c = SmartCrusher::new(cfg);
        let items: Vec<Value> = (0..30).map(|i| json!({"id": i, "tag": "ok"})).collect();
        let r1 = c.crush_array(&items, "", 1.0);
        let r2 = c.crush_array(&items, "", 1.0);
        assert_eq!(r1.ccr_hash, r2.ccr_hash);
        assert!(r1.ccr_hash.is_some());
    }

    #[test]
    fn ccr_hash_changes_with_input() {
        let cfg = SmartCrusherConfig {
            lossless_min_savings_ratio: 0.99,
            ..Default::default()
        };
        let c = SmartCrusher::new(cfg);
        let a: Vec<Value> = (0..30).map(|i| json!({"id": i})).collect();
        let b: Vec<Value> = (100..130).map(|i| json!({"id": i})).collect();
        let ra = c.crush_array(&a, "", 1.0);
        let rb = c.crush_array(&b, "", 1.0);
        assert_ne!(ra.ccr_hash, rb.ccr_hash);
    }

    #[test]
    fn lossy_without_compaction_still_emits_ccr_hash() {
        // The CCR-Dropped restoration applies regardless of whether
        // lossless was attempted — without_compaction also gets the
        // ccr_hash on row drops.
        let c = SmartCrusher::without_compaction(SmartCrusherConfig::default());
        let items: Vec<Value> = (0..30).map(|_| json!({"status": "ok"})).collect();
        let result = c.crush_array(&items, "", 1.0);
        if result.items.len() < items.len() {
            assert!(result.ccr_hash.is_some());
            assert!(!result.dropped_summary.is_empty());
        }
    }

    #[test]
    fn passthrough_paths_do_not_emit_ccr_hash() {
        // Tier-1 boundary (items.len() <= adaptive_k): nothing
        // dropped, no CCR. Skip path: same.
        let c = crusher();
        let small: Vec<Value> = (0..3).map(|i| json!({"id": i})).collect();
        let r = c.crush_array(&small, "", 1.0);
        assert!(r.ccr_hash.is_none());
        assert_eq!(r.dropped_summary, "");
    }

    #[test]
    fn compaction_skips_non_object_array() {
        // Compactor returns Untouched for non-object arrays → no
        // compacted field populated, no kind tag.
        let c = SmartCrusherBuilder::new(SmartCrusherConfig::default())
            .with_default_oss_setup()
            .with_default_compaction()
            .build();
        let items: Vec<Value> = (0..30).map(|i| json!(i)).collect();
        let result = c.crush_array(&items, "", 1.0);
        assert!(result.compacted.is_none());
        assert!(result.compaction_kind.is_none());
    }

    // ---------- Stage 3c.2 PR5: walker-integration in process_value ----------

    #[test]
    fn process_string_short_string_passthrough() {
        let c = SmartCrusher::new(SmartCrusherConfig::default());
        let (out, info) = c.process_value(&json!("hello world"), 0, "", 1.0);
        assert_eq!(out, json!("hello world"));
        assert!(info.is_empty());
    }

    #[test]
    fn process_string_stringified_json_array_recurses() {
        // A string-typed field whose value is a JSON-encoded array of
        // dicts. process_value should parse it, recurse, and return
        // the processed JSON re-rendered as a string.
        let c = SmartCrusher::new(SmartCrusherConfig::default());
        let big_array_json = serde_json::to_string(
            &(0..50)
                .map(|i| json!({"id": i, "level": "info", "msg": "ok"}))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let doc = json!({"payload": big_array_json.clone()});
        let (out, info) = c.process_value(&doc, 0, "", 1.0);
        // payload still a string-typed field — we preserved the
        // wrapping shape — but its content was processed.
        let payload = out.pointer("/payload").and_then(|v| v.as_str()).unwrap();
        // Either compressed or unchanged; if compressed, info reflects.
        // For 50 items with low-uniqueness, compression should fire.
        // The strategy info should mention string_json processing.
        assert!(
            info.contains("string_json") || payload != big_array_json,
            "expected processing trace; info={info}, len before={}, after={}",
            big_array_json.len(),
            payload.len(),
        );
    }

    #[test]
    fn process_string_opaque_blob_becomes_ccr_marker() {
        let c = SmartCrusher::new(SmartCrusherConfig::default());
        let big_b64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=".repeat(8);
        let doc = json!({"id": 1, "blob": big_b64});
        let (out, _info) = c.process_value(&doc, 0, "", 1.0);
        let blob = out.pointer("/blob").and_then(|v| v.as_str()).unwrap();
        assert!(blob.starts_with("<<ccr:"), "got: {blob}");
        assert!(blob.contains(",base64,"));
    }

    #[test]
    fn text_that_is_most_of_the_answer_is_never_hidden() {
        let c = SmartCrusher::new(SmartCrusherConfig::default());
        let file: String = (0..60)
            .map(|i| format!("def f{i}(x):\n    return x < {i}\n"))
            .collect();
        let html = "<li>one</li><p>two</p>\n".repeat(60);
        for text in [file, html] {
            let wrapped = json!({"result": text.as_str()});
            let nested = json!({"status": "ok", "value": wrapped.to_string()});
            let mut rows: Vec<Value> = (0..20).map(|i| json!({"id": i, "out": "ok"})).collect();
            rows[3]["out"] = json!(text.as_str());
            let escaped: String = text.encode_utf16().map(|u| format!("\\u{u:04x}")).collect();
            let docs = [wrapped, nested, Value::Array(rows)].map(|doc| doc.to_string());
            for doc in docs
                .into_iter()
                .chain([format!(r#"{{"result":"{escaped}"}}"#)])
            {
                let out = c.crush(&doc, "", 1.0).compressed;
                assert!(
                    !out.contains(",string,") && !out.contains(",html,"),
                    "hidden: {out}"
                );
            }
        }
    }

    #[test]
    fn many_texts_that_add_up_to_the_answer_are_never_hidden() {
        let c = SmartCrusher::new(SmartCrusherConfig::default());
        let rows: Vec<Value> = (0..40)
            .map(|i| json!({"id": i, "body": format!("note {i} {}", "some words here. ".repeat(30))}))
            .collect();
        let out = c
            .crush(&json!({"rows": rows}).to_string(), "", 1.0)
            .compressed;
        assert!(!out.contains("<<ccr:"), "hidden: {out}");
        assert!(out.contains("{id:int,body:string}"), "no table: {out}");
    }

    #[test]
    fn rows_that_hold_most_of_the_text_are_never_dropped() {
        // A dotted key does not survive the table check, so these rows used
        // to be sampled.
        let c = SmartCrusher::new(SmartCrusherConfig::default());
        let text = |i: usize| format!("failure {i} {}", "in the billing worker ".repeat(25));
        let rows: Vec<Value> = (0..200)
            .map(|i| json!({"n": i, "log.message": text(i), "level": "info"}))
            .collect();
        let texts: Vec<Value> = (0..40).map(|i| json!(text(i))).collect();
        let inside = json!({"result": json!(rows).to_string()});
        for doc in [json!(rows), json!({"texts": texts}), inside] {
            let out = c.crush(&doc.to_string(), "", 1.0).compressed;
            assert!(!out.contains("<<ccr:"), "hidden: {out}");
        }
    }

    #[test]
    fn short_rows_can_still_be_sampled() {
        let c = SmartCrusher::new(SmartCrusherConfig::default());
        let ids: Vec<Value> = (0..300).map(|i| json!(format!("id-{i}"))).collect();
        let out = c
            .crush(&json!({"ids": ids}).to_string(), "", 1.0)
            .compressed;
        assert!(out.contains("_items_offloaded>>"), "{out}");
    }

    #[test]
    fn a_table_of_lists_or_objects_is_smaller_than_its_rows() {
        let c = SmartCrusher::new(SmartCrusherConfig::default());
        for cell in [json!(["a", "b"]), json!({"x": {"y": "z"}})] {
            let rows: Vec<Value> = (0..20).map(|i| json!({"id": i, "v": cell})).collect();
            let doc = Value::Array(rows).to_string();
            let out = c.crush(&doc, "", 1.0).compressed;
            assert!(
                out.len() <= doc.len(),
                "{} -> {}: {out}",
                doc.len(),
                out.len()
            );
        }
    }

    #[test]
    fn text_that_is_a_small_part_of_the_answer_can_still_be_hidden() {
        let c = SmartCrusher::new(SmartCrusherConfig::default());
        let doc = json!({
            "a": "first note, long enough to hide. ".repeat(20),
            "b": "second note, long enough to hide. ".repeat(20),
            "c": "third note, long enough to hide. ".repeat(20),
            "main": "the answer itself. ".repeat(150),
        });
        let out = c.crush(&doc.to_string(), "", 1.0).compressed;
        assert_eq!(out.matches(",string,").count(), 3, "{out}");
    }

    #[test]
    fn prose_hook_preserves_html_opaque_routing() {
        let c = SmartCrusher::new(SmartCrusherConfig::default());
        let html = "<html><body><p>".to_string() + &"x".repeat(300) + "</p></body></html>";
        let hook = |_leaf: &str, _query: &str| -> Option<(String, String)> {
            Some(("compressed prose".to_string(), "prose-key".to_string()))
        };
        let (out, info) =
            c.process_string_with_hook(&html, 0, "recovery", 1.0, Some(&hook), usize::MAX);
        let routed = out.as_str().expect("html stays string");
        assert!(routed.contains(",html,"));
        assert_eq!(info, "string_ccr:html");
    }

    #[test]
    fn prose_hook_runs_for_dict_array_rows() {
        let c = SmartCrusher::new(SmartCrusherConfig::default());
        let prose = (0..12)
            .map(|i| format!("Segment {i} documents recovery safeguards for this field."))
            .collect::<Vec<_>>()
            .join(" ");
        let rows = (0..5)
            .map(|i| serde_json::json!({"id": i, "summary": prose}))
            .collect::<Vec<_>>();
        let input = Value::Array(rows);
        let hook = |leaf: &str, _query: &str| -> Option<(String, String)> {
            if leaf.contains("recovery safeguards") {
                Some(("<<ccr:prose-key>>".to_string(), "prose-key".to_string()))
            } else {
                None
            }
        };

        let (out, info) =
            c.process_value_with_hook(&input, 0, "recovery", 1.0, Some(&hook), usize::MAX);
        let rendered = out.to_string();
        assert!(rendered.contains("<<ccr:prose-key>>"));
        assert!(info.contains("string_prose:prose-key"));
    }

    #[test]
    fn unchanged_stringified_json_container_skips_prose_hook() {
        let c = SmartCrusher::new(SmartCrusherConfig::default());
        let payload = serde_json::json!({
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa": "short",
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb": "still short",
            "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc": "tiny",
            "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd": "small"
        })
        .to_string();
        let hook = |leaf: &str, _query: &str| -> Option<(String, String)> {
            (leaf.len() > 256).then_some(("<<ccr:prose-key>>".to_string(), "prose-key".to_string()))
        };
        let (out, info) =
            c.process_string_with_hook(&payload, 0, "recovery", 1.0, Some(&hook), usize::MAX);
        let routed = out.as_str().expect("stringified JSON stays string");
        assert_eq!(routed, payload);
        assert!(info.is_empty());
    }

    #[test]
    fn process_string_top_level_string_processed() {
        // crush() takes a string; if it doesn't parse as JSON, today's
        // behavior returns it unchanged. But if it's a stringified
        // JSON object/array, it should now get processed.
        let c = SmartCrusher::new(SmartCrusherConfig::default());
        // Non-JSON top-level string — passthrough.
        let plain = "just some plain text";
        let result = c.crush(plain, "", 1.0);
        assert_eq!(result.compressed, plain);
    }

    #[test]
    fn process_string_does_not_alter_short_quoted_strings() {
        // Strings that look JSON-like but are short shouldn't be
        // CCR-substituted.
        let c = SmartCrusher::new(SmartCrusherConfig::default());
        let doc = json!({"msg": "{this looks like json but isnt}"});
        let (out, _) = c.process_value(&doc, 0, "", 1.0);
        assert_eq!(out, doc);
    }

    #[test]
    fn process_string_helper_parses_only_containers() {
        assert!(try_parse_json_container("{\"a\":1}").is_some());
        assert!(try_parse_json_container("[1,2,3]").is_some());
        assert!(try_parse_json_container("123").is_none()); // bare scalar
        assert!(try_parse_json_container("\"hello\"").is_none()); // bare string
        assert!(try_parse_json_container("not json").is_none());
        assert!(try_parse_json_container("{malformed").is_none());
    }

    // ---------- enable_ccr_marker gate (PR #301 re-land) ----------

    #[test]
    fn enable_ccr_marker_false_suppresses_marker_and_store() {
        // The Rust-side gate. Compression still runs (rows drop) but
        // the result carries no marker text, no hash, and the CCR
        // store does NOT grow — there's no point storing what nothing
        // in the prompt can reference.
        use crate::ccr::InMemoryCcrStore;
        use crate::transforms::smart_crusher::SmartCrusherBuilder;
        use std::sync::Arc;

        let store: Arc<dyn CcrStore> = Arc::new(InMemoryCcrStore::new());
        let cfg = SmartCrusherConfig {
            lossless_min_savings_ratio: 0.99, // force lossy path
            enable_ccr_marker: false,
            ..SmartCrusherConfig::default()
        };
        let c = SmartCrusherBuilder::new(cfg)
            .with_ccr_store(Arc::clone(&store))
            .build();
        let items: Vec<Value> = (0..50).map(|_| json!({"status": "ok"})).collect();

        let store_len_before = store.len();
        let result = c.crush_array(&items, "", 1.0);
        let store_len_after = store.len();

        // Rows were dropped (we built 50, kept fewer).
        assert!(result.items.len() < items.len(), "lossy path didn't fire");
        // Gate held: no marker, no hash.
        assert!(result.ccr_hash.is_none(), "ccr_hash should be None");
        assert!(
            result.dropped_summary.is_empty(),
            "dropped_summary should be empty, got: {:?}",
            result.dropped_summary
        );
        // Store did NOT grow.
        assert_eq!(
            store_len_after, store_len_before,
            "ccr_store grew despite enable_ccr_marker=false"
        );
    }

    #[test]
    fn enable_ccr_marker_true_is_default_behavior() {
        // Default config still emits markers + stores when rows drop.
        // Sanity: the gate is opt-out, not opt-in.
        use crate::ccr::InMemoryCcrStore;
        use crate::transforms::smart_crusher::SmartCrusherBuilder;
        use std::sync::Arc;

        let store: Arc<dyn CcrStore> = Arc::new(InMemoryCcrStore::new());
        let cfg = SmartCrusherConfig {
            lossless_min_savings_ratio: 0.99, // force lossy path
            ..SmartCrusherConfig::default()
        };
        // Default: enable_ccr_marker = true.
        assert!(cfg.enable_ccr_marker);
        let c = SmartCrusherBuilder::new(cfg)
            .with_ccr_store(Arc::clone(&store))
            .build();
        let items: Vec<Value> = (0..50).map(|_| json!({"status": "ok"})).collect();

        let store_len_before = store.len();
        let result = c.crush_array(&items, "", 1.0);
        let store_len_after = store.len();

        assert!(result.items.len() < items.len(), "lossy path didn't fire");
        assert!(result.ccr_hash.is_some(), "default should produce a hash");
        assert!(
            result.dropped_summary.contains("<<ccr:"),
            "default should produce a marker: {:?}",
            result.dropped_summary
        );
        assert!(
            store_len_after > store_len_before,
            "default should write to ccr_store"
        );
    }

    #[test]
    fn enable_ccr_marker_false_suppresses_opaque_markers() {
        // Opaque-blob path symmetry. A long string cell normally renders
        // as a `<<ccr:HASH,kind,size>>` marker in the lossless table.
        // With `enable_ccr_marker = false` it must render inline instead,
        // so no configuration leaks markers into a "lossless-only" prompt.
        let rows: Vec<Value> = (0..10)
            .map(|i| json!({"path": "a.py", "line": i, "content": "x".repeat(300)}))
            .collect();

        // ratio 0.0 forces the lossless table to ship, exercising the
        // compactor's opaque arm directly (not the lossy row-drop path).
        let off = SmartCrusher::new(SmartCrusherConfig {
            lossless_min_savings_ratio: 0.0,
            enable_ccr_marker: false,
            ..SmartCrusherConfig::default()
        });
        let rendered_off = off
            .crush_array(&rows, "", 1.0)
            .compacted
            .expect("lossless table should ship at ratio 0.0");
        assert!(
            !rendered_off.contains("<<ccr:"),
            "opaque marker leaked despite enable_ccr_marker=false: {rendered_off}"
        );
        assert!(
            rendered_off.contains(&"x".repeat(300)),
            "blob should be inline when markers are off: {rendered_off}"
        );

        // Default (markers on) still emits the opaque marker — the gate
        // is opt-out, not opt-in.
        let on = SmartCrusher::new(SmartCrusherConfig {
            lossless_min_savings_ratio: 0.0,
            ..SmartCrusherConfig::default()
        });
        let rendered_on = on
            .crush_array(&rows, "", 1.0)
            .compacted
            .expect("lossless table should ship at ratio 0.0");
        assert!(
            rendered_on.contains("<<ccr:"),
            "default should still emit the opaque marker: {rendered_on}"
        );
    }

    // ---------- lossless_only mode (PR part 2) ----------

    #[test]
    fn lossless_only_leaves_array_uncompacted_instead_of_dropping() {
        // When the lossless table can't win (forced via ratio 0.99),
        // lossless_only must NOT fall through to the lossy row-drop path.
        // The array passes through untouched, so it is marker-free and
        // byte-recoverable (every original row is preserved verbatim).
        let rows: Vec<Value> = (0..50)
            .map(|i| json!({"path": "a.py", "line": i, "content": "x".repeat(300)}))
            .collect();

        let crusher = SmartCrusher::new(SmartCrusherConfig {
            lossless_min_savings_ratio: 0.99, // force the would-be-lossy path
            lossless_only: true,
            ..SmartCrusherConfig::default()
        });
        let result = crusher.crush_array(&rows, "", 1.0);

        assert_eq!(result.items, rows, "lossless_only must not drop rows");
        assert!(result.ccr_hash.is_none(), "no hash under lossless_only");
        assert!(
            result.dropped_summary.is_empty(),
            "no drop sentinel under lossless_only: {:?}",
            result.dropped_summary
        );
        assert!(
            result.compacted.is_none(),
            "nothing shipped, nothing dropped"
        );
    }

    #[test]
    fn lossless_only_inlines_opaque_blobs_when_table_ships() {
        // When the lossless table DOES win, opaque cells render inline
        // (no marker) because lossless_only suppresses opaque offload.
        let rows: Vec<Value> = (0..10)
            .map(|i| json!({"path": "a.py", "line": i, "content": "x".repeat(300)}))
            .collect();
        let crusher = SmartCrusher::new(SmartCrusherConfig {
            lossless_min_savings_ratio: 0.0, // table ships
            lossless_only: true,
            ..SmartCrusherConfig::default()
        });
        let rendered = crusher
            .crush_array(&rows, "", 1.0)
            .compacted
            .expect("table should ship at ratio 0.0");
        assert!(
            !rendered.contains("<<ccr:"),
            "opaque marker leaked under lossless_only: {rendered}"
        );
        assert!(
            rendered.contains(&"x".repeat(300)),
            "blob should be inline under lossless_only: {rendered}"
        );
    }

    #[test]
    fn lossless_only_never_writes_to_ccr_store() {
        // Load-bearing invariant for the Python per-call override: a
        // lossless_only crusher MUST NOT write to the CCR store. Force
        // the would-be-lossy row-drop path (ratio 0.99) and assert the
        // store does not grow. This pins the early-return guard that the
        // `debug_assert` in `crush_array` documents — if that return is
        // ever removed, this test (and the alternate-crusher design)
        // breaks loudly.
        use crate::ccr::InMemoryCcrStore;
        use crate::transforms::smart_crusher::SmartCrusherBuilder;
        use std::sync::Arc;

        let store: Arc<dyn CcrStore> = Arc::new(InMemoryCcrStore::new());
        let cfg = SmartCrusherConfig {
            lossless_min_savings_ratio: 0.99, // force the would-be-lossy path
            lossless_only: true,
            ..SmartCrusherConfig::default()
        };
        let c = SmartCrusherBuilder::new(cfg)
            .with_ccr_store(Arc::clone(&store))
            .build();
        let items: Vec<Value> = (0..50).map(|_| json!({"status": "ok"})).collect();

        let store_len_before = store.len();
        let result = c.crush_array(&items, "", 1.0);

        assert_eq!(
            result.items, items,
            "lossless_only must keep every row (no drop)"
        );
        assert!(result.ccr_hash.is_none(), "no hash under lossless_only");
        assert_eq!(
            store.len(),
            store_len_before,
            "ccr_store grew under lossless_only — invariant violated"
        );
    }

    #[test]
    fn lossless_only_keeps_every_mixed_array_item() {
        // The mixed-array crusher samples its string and number groups
        // and drops the rest with no marker (#3625).
        let items: Vec<Value> = (0..40)
            .map(|i| {
                if i % 2 == 0 {
                    json!(format!("entry-{i}"))
                } else {
                    json!(i)
                }
            })
            .collect();

        let (lossy, _) = crusher().crush_mixed_array(&items, "", 1.0);
        assert!(lossy.len() < items.len(), "default config should drop");

        let strict = SmartCrusher::new(SmartCrusherConfig {
            lossless_only: true,
            ..SmartCrusherConfig::default()
        });
        let (out, strategy) = strict.crush_mixed_array(&items, "", 1.0);
        assert_eq!(out, items, "lossless_only must keep every item");
        assert_eq!(strategy, "mixed:lossless_only");
    }

    #[test]
    fn lossless_only_crush_keeps_non_dict_arrays_and_object_keys() {
        // End-to-end through `crush()`, starting from the #3625 report:
        // an object whose value is a string array lost 38 of 53 items
        // with no marker even though lossless_only was set.
        let mut meta = serde_json::Map::new();
        for i in 0..40 {
            meta.insert(
                format!("k{i:02}"),
                json!(format!(
                    "long description for entry {i}, above the small-value floor"
                )),
            );
        }
        let doc = json!({
            "slugs": (0..53).map(|i| format!("r{i}")).collect::<Vec<_>>(),
            "sizes": (1..=40).collect::<Vec<_>>(),
            "mixed": (0..40)
                .map(|i| if i % 2 == 0 { json!(format!("entry-{i}")) } else { json!(i) })
                .collect::<Vec<_>>(),
            "meta": meta,
        });
        let content = doc.to_string();

        let lossy: Value = serde_json::from_str(&crusher().crush(&content, "", 1.0).compressed)
            .expect("default output is JSON");
        assert_ne!(lossy, doc, "default config should drop items");
        // Object keys are not sampled records: default mode may crush
        // nested arrays but must keep every property of `meta`.
        assert_eq!(
            lossy["meta"], doc["meta"],
            "default mode must keep object keys"
        );

        let strict = SmartCrusher::new(SmartCrusherConfig {
            lossless_only: true,
            ..SmartCrusherConfig::default()
        });
        let result = strict.crush(&content, "", 1.0);
        assert!(
            !result.compressed.contains("<<ccr:"),
            "marker leaked under lossless_only: {}",
            result.compressed
        );
        let parsed: Value =
            serde_json::from_str(&result.compressed).expect("lossless_only output is JSON");
        assert_eq!(parsed, doc, "lossless_only output must decode to the input");
    }

    // Regression tests for headroomlabs-ai/headroom#4683:
    // `factor_out_constants` dropped every dict row of a mixed array,
    // and the `_constant_fields` sentinel was counted as a kept row.

    /// Crusher with `factor_out_constants` set as given; dedup off so the
    /// row counts below are the planner's, not dedup's.
    fn factoring_crusher(factor_out_constants: bool) -> SmartCrusher {
        SmartCrusher::without_compaction(SmartCrusherConfig {
            factor_out_constants,
            dedup_identical_items: false,
            ..SmartCrusherConfig::default()
        })
    }

    /// `n` dict rows with two constant keys and two varying ones.
    fn rows_with_constants(n: usize) -> Vec<Value> {
        (0..n)
            .map(|i| {
                json!({
                    "level": i % 3,
                    "msg": format!("request handled in {} ms", i % 10),
                    "region": "us-west-2",
                    "kind": "event",
                })
            })
            .collect()
    }

    #[test]
    fn factored_mixed_array_keeps_the_same_dict_rows() {
        let mut items = rows_with_constants(40);
        items.extend((0..10).map(|i| json!(format!("note {i}"))));

        let (plain, plain_strategy) = factoring_crusher(false).crush_mixed_array(&items, "", 1.0);
        let (factored, factored_strategy) =
            factoring_crusher(true).crush_mixed_array(&items, "", 1.0);

        assert!(
            plain.iter().any(Value::is_object),
            "control keeps dict rows"
        );
        assert_eq!(factored, plain, "flag must not change which rows survive");
        assert_eq!(factored_strategy, plain_strategy);
    }

    #[test]
    fn factored_marker_counts_only_real_dropped_rows() {
        let items = rows_with_constants(40);
        let plain = factoring_crusher(false).crush_array(&items, "", 1.0);
        let factored = factoring_crusher(true).crush_array(&items, "", 1.0);

        assert!(factored.items[0].get("_constant_fields").is_some());
        let real_kept = factored.items.len() - 1;
        let dropped = items.len() - real_kept;
        assert!(dropped > 1);
        assert!(
            factored
                .dropped_summary
                .ends_with(&format!(" {dropped}_rows_offloaded>>")),
            "marker {:?} must count {dropped} dropped rows",
            factored.dropped_summary
        );
        assert_eq!(factored.dropped_summary, plain.dropped_summary);
    }

    #[test]
    fn factored_single_dropped_row_still_writes_marker_and_stores() {
        let items = rows_with_constants(16);
        let c = factoring_crusher(true);
        let result = c.crush_array(&items, "", 1.0);

        assert!(result.items[0].get("_constant_fields").is_some());
        assert_eq!(
            result.items.len() - 1,
            items.len() - 1,
            "one real row dropped"
        );
        assert!(
            result.dropped_summary.ends_with(" 1_rows_offloaded>>"),
            "marker missing: {:?}",
            result.dropped_summary
        );
        let hash = result.ccr_hash.expect("ccr_hash set when a row is dropped");
        let stored = c
            .ccr_store()
            .and_then(|store| store.get(&hash))
            .expect("dropped row must be retrievable from the CCR store");
        let stored: Vec<Value> = serde_json::from_str(&stored).expect("stored payload is JSON");
        assert_eq!(stored, items);
    }

    #[test]
    fn factored_mixed_array_keeps_a_real_row_shaped_like_the_sentinel() {
        // An input row that looks like the sentinel, in a dict group
        // small enough that crush_array passes it through unchanged.
        let mut items = vec![json!({"_constant_fields": {"source": "upstream"}})];
        items.extend((0..5).map(|i| json!({"id": i, "name": format!("row {i}")})));
        items.extend((0..3).map(|i| json!(format!("note {i}"))));

        let (crushed, strategy) = factoring_crusher(true).crush_mixed_array(&items, "", 1.0);

        assert!(strategy.contains("dict:6->6"), "strategy {strategy:?}");
        assert_eq!(crushed, items, "every row passes through unchanged");
    }
}
