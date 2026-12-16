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
/// the f64 parse the comparison rests on. So does any input the parse
/// would not keep whole ([`parses_faithfully`]): an object that repeats a
/// key, or one keyed `$serde_json::private::*`, which serde_json reads as
/// a number or raw value.
///
/// [`parses_faithfully`]: crate::transforms::smart_crusher::compaction::parses_faithfully
pub fn csv_schema_table(text: &str) -> Option<String> {
    use crate::transforms::smart_crusher::compaction::{
        parses_faithfully, ClassifyConfig, CompactConfig, CompactionStage,
    };
    let long_number = text
        .as_bytes()
        .split(|b| !b.is_ascii_digit())
        .any(|run| run.len() >= 16);
    if long_number || !parses_faithfully(text) {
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

/// The smallest exact rewrite of `text` and the strategy of its last
/// step, or `None` when nothing applied. Runs the folds that fit
/// `content_type` in a fixed order, [`PathHeading`], [`SearchHeading`],
/// [`LineRuns`], each on the previous step's output. Every fold verifies
/// its own inverse, so the chain inverts by undoing the steps in reverse.
/// Deterministic: same input, same bytes. [`TerminalCleanup`] is not
/// part of it.
pub fn lossless_pass(text: &str, content_type: ContentType) -> Option<(String, &'static str)> {
    let folds: [&dyn ReformatTransform; 3] = [&PathHeading, &SearchHeading, &LineRuns];
    let mut best: Option<(String, &'static str)> = None;
    for fold in folds
        .into_iter()
        .filter(|f| f.applies_to().contains(&content_type))
    {
        let input = best.as_ref().map_or(text, |(s, _)| s.as_str());
        if let Ok(out) = fold.apply(input) {
            best = Some((out.output, fold.name()));
        }
    }
    best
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
    fn folds_repeated_lines_and_keeps_colour_codes() {
        let line = "\x1b[33mwarning: unused variable `x`\x1b[0m";
        let text = format!("{line}\n{line}\n{line}\n{line}\n");
        assert_eq!(
            lossless_pass(&text, ContentType::BuildOutput),
            Some((format!("{line}\n... (repeated 4 times)\n"), "line_runs"))
        );
    }

    #[test]
    fn terminal_cleanup_is_not_a_lossless_strategy() {
        assert!(!LOSSLESS_STRATEGIES.contains(&TerminalCleanup.name()));
        assert_eq!(
            lossless_pass("\x1b[1mok\x1b[0m\n", ContentType::BuildOutput),
            None
        );
    }

    #[test]
    fn source_code_is_left_alone() {
        let text = "fn main() {}\nfn main() {}\nfn main() {}\n";
        assert_eq!(lossless_pass(text, ContentType::SourceCode), None);
    }
}
