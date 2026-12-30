//! Python bindings for the lossless reformats in
//! `headroom_core::transforms::pipeline::reformats`.
//!
//! `headroom/transforms/lossless_compaction.py` calls these for the run
//! collapse and the grep directory heading (and their exact inverses),
//! byte-identical to the Python bodies they replaced (for ASCII digits and
//! whitespace).
//! `compact_lossless` runs the lossless pass the Rust live zone runs;
//! `terminal_cleanup` is the separate, not lossless, colour-code removal.

use headroom_core::transforms::pipeline::reformats::{
    csv_schema_table, line_runs, lossless_pass, search_heading as search, TerminalCleanup,
    STRATEGY_CSV_SCHEMA,
};
use headroom_core::transforms::terminal_command;
use headroom_core::transforms::ContentType;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;

/// The lossless pass for `content_type` (any spelling `ContentType`
/// parses, e.g. `"build"` or `"build_output"`). Returns `(text, strategy)`:
/// the smallest verified rewrite and the strategy of its last step, or the
/// input and `None` when nothing applies. A JSON array gets the verified
/// csv-schema table instead. Never removes colour codes.
#[pyfunction]
fn compact_lossless(
    py: Python<'_>,
    text: PyBackedStr,
    content_type: &str,
) -> PyResult<(String, Option<&'static str>)> {
    let ct: ContentType = content_type
        .parse()
        .map_err(|_| PyValueError::new_err(format!("unknown content type {content_type:?}")))?;
    Ok(py.detach(|| {
        let text = text.as_ref();
        let best = if ct == ContentType::JsonArray {
            csv_schema_table(text).map(|t| (t, STRATEGY_CSV_SCHEMA))
        } else {
            lossless_pass(text, ct)
        };
        match best {
            Some((out, strategy)) => (out, Some(strategy)),
            None => (text.to_string(), None),
        }
    }))
}

/// `text` without what a terminal never shows (colour, titles, cursor
/// toggles), or `None` when that equals the input or the input holds an
/// effect `TerminalCleanup` does not model. Not lossless: for command
/// output only.
#[pyfunction]
fn terminal_cleanup(py: Python<'_>, text: PyBackedStr) -> Option<String> {
    py.detach(|| TerminalCleanup.normalize(&text))
}

/// Whether the output of shell `command` may get terminal cleanup: the
/// one allowlist the Rust live zone uses too.
#[pyfunction]
fn terminal_command_allows_cleanup(command: &str) -> bool {
    terminal_command::command_allows_cleanup(command)
}

#[pyfunction]
fn lossless_collapse_runs(py: Python<'_>, text: PyBackedStr) -> String {
    py.detach(|| line_runs::collapse_runs(&text))
}

/// `None` when the expansion would exceed `max_len` bytes.
#[pyfunction]
fn lossless_expand_runs(py: Python<'_>, text: PyBackedStr, max_len: usize) -> Option<String> {
    py.detach(|| line_runs::expand_runs(&text, max_len))
}

#[pyfunction]
#[pyo3(signature = (text, backslash = false))]
fn lossless_search_dir_heading(py: Python<'_>, text: PyBackedStr, backslash: bool) -> String {
    py.detach(|| search::search_dir_heading(&text, backslash))
}

#[pyfunction]
#[pyo3(signature = (text, backslash = false))]
fn lossless_search_dir_unheading(py: Python<'_>, text: PyBackedStr, backslash: bool) -> String {
    py.detach(|| search::search_dir_unheading(&text, backslash))
}

/// Register every function above on the `_core` module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(compact_lossless, m)?)?;
    m.add_function(wrap_pyfunction!(terminal_cleanup, m)?)?;
    m.add_function(wrap_pyfunction!(terminal_command_allows_cleanup, m)?)?;
    m.add_function(wrap_pyfunction!(lossless_collapse_runs, m)?)?;
    m.add_function(wrap_pyfunction!(lossless_expand_runs, m)?)?;
    m.add_function(wrap_pyfunction!(lossless_search_dir_heading, m)?)?;
    m.add_function(wrap_pyfunction!(lossless_search_dir_unheading, m)?)?;
    Ok(())
}
