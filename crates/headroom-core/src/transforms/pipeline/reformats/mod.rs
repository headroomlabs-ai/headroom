//! Reformat transforms — pack denser without dropping any information.
//!
//! Every transform here implements [`super::traits::ReformatTransform`].
//! Output bytes are semantically equivalent to input bytes (the LLM
//! reading them gets the same data, just with fewer characters). No
//! CCR involvement; no marker emission.
//!
//! Exactly reversible (each verifies its own inverse before returning):
//! [`LineRuns`], [`SearchHeading`], [`PathHeading`].
//!
//! Not lossless, kept apart from the folds above: [`TerminalCleanup`]
//! removes colour codes from command output (the terminal-visible text
//! is identical, the bytes are not). Callers run it only on a known
//! non-read shell command and never in byte-exact mode.

pub mod json_minifier;
pub mod line_runs;
pub mod log_template;
pub mod path_heading;
pub mod search_heading;
pub mod terminal_cleanup;
mod text_lines;

use super::traits::ReformatTransform;
use crate::transforms::ContentType;

pub use json_minifier::JsonMinifier;
pub use line_runs::LineRuns;
pub use log_template::LogTemplate;
pub use path_heading::PathHeading;
pub use search_heading::SearchHeading;
pub use terminal_cleanup::TerminalCleanup;

/// Strategies whose output carries everything the input did (the
/// [`lossless_pass`] steps, [`csv_schema_table`] and `json_minifier`), so
/// a block they rewrote
/// needs no CCR retrieval marker.
pub const LOSSLESS_STRATEGIES: &[&str] = &[
    "json_minifier",
    "terminal_cleanup",
    "line_runs",
    "path_heading",
    "search_heading",
    STRATEGY_CSV_SCHEMA,
];

/// Strategy of [`csv_schema_table`].
pub const STRATEGY_CSV_SCHEMA: &str = "csv_schema";

/// A JSON array of objects as a csv-schema table, only when the table
/// decodes back to exactly the parsed items and is shorter than `text`.
/// Opaque-blob markers are off (nothing may need retrieval), and a number
/// with 16 or more digits declines the whole input: it may not survive
/// the f64 parse the comparison rests on. So does an object that repeats
/// a key: the parse keeps only its last value.
pub fn csv_schema_table(text: &str) -> Option<String> {
    use crate::transforms::smart_crusher::compaction::{
        keys_are_unique, ClassifyConfig, CompactConfig, CompactionStage,
    };
    let long_number = text
        .as_bytes()
        .split(|b| !b.is_ascii_digit())
        .any(|run| run.len() >= 16);
    if long_number || !keys_are_unique(text) {
        return None;
    }
    let items: Vec<serde_json::Value> = serde_json::from_str(text).ok()?;
    let stage = CompactionStage::csv_schema(CompactConfig {
        classify: ClassifyConfig {
            emit_opaque_markers: false,
            ..ClassifyConfig::default()
        },
        ..CompactConfig::default()
    });
    let (compaction, rendered) = stage.run(&items);
    (compaction.was_compacted()
        && rendered.len() < text.len()
        && stage.round_trips(&rendered, &items))
    .then_some(rendered)
}

/// What the lossless reformats made of one block.
#[derive(Debug, Default)]
pub struct LosslessPass {
    /// The terminal-visible text, when it differs from the input.
    pub normalized: Option<String>,
    /// The smallest lossless rewrite (normalised, then folded) and the
    /// strategy of its last step; `None` when nothing applied.
    pub best: Option<(String, &'static str)>,
}

/// Run every lossless reformat that fits `content_type`, in a fixed
/// order: [`TerminalCleanup`], then the exact folds [`PathHeading`],
/// [`SearchHeading`], [`LineRuns`], each on the previous step's output.
/// Every fold verifies its own inverse, so the chain inverts by undoing
/// the steps in reverse. Deterministic: same input, same bytes.
pub fn lossless_pass(text: &str, content_type: ContentType) -> LosslessPass {
    let fits = |t: &dyn ReformatTransform| t.applies_to().contains(&content_type);
    let normalized = fits(&TerminalCleanup)
        .then(|| TerminalCleanup.normalize(text))
        .flatten();
    let mut best = normalized.clone().map(|n| (n, TerminalCleanup.name()));
    let folds: [&dyn ReformatTransform; 3] = [&PathHeading, &SearchHeading, &LineRuns];
    for fold in folds.into_iter().filter(|f| fits(*f)) {
        let input = best.as_ref().map_or(text, |(s, _)| s.as_str());
        if let Ok(out) = fold.apply(input) {
            best = Some((out.output, fold.name()));
        }
    }
    LosslessPass { normalized, best }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_schema_table_declines_a_repeated_key() {
        let rows: Vec<String> = (0..8)
            .map(|i| format!(r#"{{"id":{i},"name":"user_{i}","ok":true}}"#))
            .collect();
        assert!(csv_schema_table(&format!("[{}]", rows.join(","))).is_some());
        let dup: Vec<String> = (0..8)
            .map(|i| format!(r#"{{"id":{i},"name":"old","ok":true,"\u006eame":"user_{i}"}}"#))
            .collect();
        assert_eq!(csv_schema_table(&format!("[{}]", dup.join(","))), None);
    }

    #[test]
    fn chains_normalisation_and_folds() {
        let line = "\x1b[33mwarning: unused variable `x`\x1b[0m";
        let text = format!("{line}\n{line}\n{line}\n{line}\n");
        let pass = lossless_pass(&text, ContentType::BuildOutput);
        assert_eq!(
            pass.normalized.as_deref(),
            Some("warning: unused variable `x`\n".repeat(4).as_str())
        );
        assert_eq!(
            pass.best,
            Some((
                "warning: unused variable `x`\n... (repeated 4 times)\n".to_string(),
                "line_runs"
            ))
        );
    }

    #[test]
    fn source_code_is_left_alone() {
        let text = "\x1b[1mfn main() {}\x1b[0m\n";
        let pass = lossless_pass(text, ContentType::SourceCode);
        assert!(pass.normalized.is_none() && pass.best.is_none());
    }
}
