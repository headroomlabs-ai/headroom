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

pub use json_minifier::JsonMinifier;
pub use line_runs::LineRuns;
pub use log_template::LogTemplate;
pub use path_heading::PathHeading;
pub use search_heading::SearchHeading;
pub use terminal_cleanup::TerminalCleanup;
