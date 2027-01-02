//! Compaction subsystem — Stage 3c.2 PR2.
//!
//! Lossless-first compaction of JSON arrays. Pipeline:
//!
//! ```text
//! input array
//!    ↓
//! [TabularCompactor] → Compaction IR (recursive tree)
//!    ↓
//! [Formatter trait] → bytes
//! ```
//!
//! The IR ([`ir::Compaction`]) is a recursive tree so we can express
//! multi-level compression: nested-uniform objects flatten into dotted
//! columns, stringified-JSON cells become sub-tables, opaque blobs
//! become CCR pointers, heterogeneous arrays partition into buckets.
//!
//! Formatters consume the IR. [`JsonFormatter`] keeps byte-equal parity
//! with today's SmartCrusher output. [`CsvSchemaFormatter`] emits a
//! token-efficient `[N]{cols}:` declaration + JSON schema header + CSV
//! rows that LLMs read reliably.
//!
//! [`JsonFormatter`]: format_json::JsonFormatter
//! [`CsvSchemaFormatter`]: format_csv_schema::CsvSchemaFormatter

pub mod classifier;
pub mod compactor;
pub mod formatter;
pub mod ir;
pub mod unique_keys;
pub mod verify;
pub mod walker;

pub use classifier::{classify_cell, CellClass, ClassifyConfig};
pub use compactor::{compact, compact_with_store, CompactConfig};
pub use formatter::{CsvSchemaFormatter, Formatter, JsonFormatter, MarkdownKvFormatter};
pub use ir::{Bucket, CellValue, Compaction, FieldSpec, OpaqueKind, Row, Schema};
pub use unique_keys::{
    has_serde_private_key, keys_are_unique, parses_faithfully, SERDE_PRIVATE_PREFIX,
};
use verify::decodes_to_with_ccr;
pub use verify::{decode, decodes_to, same_json};
pub use walker::{
    compact_document, emit_opaque_ccr_marker, try_parse_json_container, DocumentCompactor,
};

/// Composed compaction stage: a config + formatter pair.
///
/// Plug into [`SmartCrusher`] via the builder's `with_compaction(...)`.
/// When configured, `crush_array` runs compaction as an opt-in
/// lossless-first stage; when absent (default), behavior is byte-equal
/// with today's lossy-only path.
///
/// [`SmartCrusher`]: super::SmartCrusher
pub struct CompactionStage {
    pub config: CompactConfig,
    pub formatter: Box<dyn Formatter>,
}

impl CompactionStage {
    /// CSV+schema formatter, default config — the recommended OSS preset.
    pub fn default_csv_schema() -> Self {
        Self {
            config: CompactConfig::default(),
            formatter: Box::new(CsvSchemaFormatter::new()),
        }
    }

    /// CSV+schema formatter with an explicit config. Used by
    /// `SmartCrusher::new` to honor the compaction heuristics carried
    /// on `SmartCrusherConfig` instead of pinning `CompactConfig::default()`.
    pub fn csv_schema(config: CompactConfig) -> Self {
        Self {
            config,
            formatter: Box::new(CsvSchemaFormatter::new()),
        }
    }

    /// JSON formatter, default config — useful for debugging or for
    /// downstream consumers that want structured rather than CSV-shaped
    /// output.
    pub fn default_json() -> Self {
        Self {
            config: CompactConfig::default(),
            formatter: Box::new(JsonFormatter::new()),
        }
    }

    /// Markdown-KV formatter, default config — opt-in trade of tokens
    /// for model read accuracy (field names repeat per row, but
    /// format-comprehension benchmarks favor KV over CSV).
    pub fn default_markdown_kv() -> Self {
        Self {
            config: CompactConfig::default(),
            formatter: Box::new(MarkdownKvFormatter::new()),
        }
    }

    /// Formatter names accepted by [`Self::from_format_name`]. The
    /// single source of truth for caller error messages (the PyO3
    /// bridge renders this list) — keep in sync with the match below.
    pub const SUPPORTED_FORMAT_NAMES: &'static [&'static str] =
        &["csv-schema", "json", "markdown-kv"];

    /// Look up a preset by its formatter name (see
    /// [`Self::SUPPORTED_FORMAT_NAMES`]). `None` for unknown names —
    /// callers own the fallback/error policy.
    pub fn from_format_name(name: &str) -> Option<Self> {
        match name {
            "csv-schema" => Some(Self::default_csv_schema()),
            "json" => Some(Self::default_json()),
            "markdown-kv" => Some(Self::default_markdown_kv()),
            _ => None,
        }
    }

    /// Run the stage end-to-end: compact + format. Returns the
    /// [`Compaction`] tree (so callers can inspect kept/total row
    /// counts) alongside the rendered bytes.
    pub fn run(&self, items: &[serde_json::Value]) -> (Compaction, String) {
        let c = compact(items, &self.config);
        let rendered = self.formatter.format(&c);
        (c, rendered)
    }

    /// Whether `rendered` (this stage's output for `items`) decodes back
    /// to exactly `items` from the text alone. Checked for the csv-schema
    /// formatter, the one with a decoder ([`verify::decodes_to`]); the
    /// `json` and `markdown-kv` presets have none yet and are taken as
    /// rendered.
    pub fn round_trips(&self, rendered: &str, items: &[serde_json::Value]) -> bool {
        self.formatter.name() != "csv-schema" || decodes_to(rendered, items)
    }

    /// Whether `rendered` decodes to exactly `items` once its
    /// `<<ccr:HASH,...>>` cells are replaced by `resolve(HASH)`: reversible
    /// with the CCR store, not from the text. Only for csv-schema.
    pub fn round_trips_with_ccr(
        &self,
        rendered: &str,
        items: &[serde_json::Value],
        resolve: verify::CcrResolver<'_>,
    ) -> bool {
        self.formatter.name() == "csv-schema" && decodes_to_with_ccr(rendered, items, resolve)
    }

    /// Like [`Self::run`], but stash every opaque-blob payload into `store`
    /// under the same hash the rendered `<<ccr:HASH,...>>` marker carries,
    /// so `GET /v1/retrieve/{hash}` and the `headroom_retrieve` tool can
    /// serve the original back. `SmartCrusher::crush_array`'s lossless
    /// branch passes the proxy's CCR store here; previously it called
    /// [`Self::run`], which rendered markers whose payload was never stored
    /// (issue #1083). When `store` is `None`, behaves exactly like
    /// [`Self::run`].
    pub fn run_with_store(
        &self,
        items: &[serde_json::Value],
        store: Option<&std::sync::Arc<dyn crate::ccr::CcrStore>>,
    ) -> (Compaction, String) {
        self.run_with_text_limit(items, store, self.config.classify.text_max_bytes)
    }

    /// [`run_with_store`](Self::run_with_store), leaving readable text longer
    /// than `text_max_bytes` in its cell (see [`ClassifyConfig`]).
    pub fn run_with_text_limit(
        &self,
        items: &[serde_json::Value],
        store: Option<&std::sync::Arc<dyn crate::ccr::CcrStore>>,
        text_max_bytes: usize,
    ) -> (Compaction, String) {
        let mut config = self.config.clone();
        config.classify.text_max_bytes = text_max_bytes;
        let c = compact_with_store(items, &config, store);
        let rendered = self.formatter.format(&c);
        (c, rendered)
    }
}

impl std::fmt::Debug for CompactionStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompactionStage")
            .field("config", &self.config)
            .field("formatter", &self.formatter.name())
            .finish()
    }
}
