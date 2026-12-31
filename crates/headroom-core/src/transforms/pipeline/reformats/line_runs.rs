//! `LineRuns` — collapse runs of identical consecutive lines, exactly
//! reversibly.
//!
//! A run of N ≥ 2 identical lines becomes the line once followed by
//! `... (repeated N times)` (the syslog convention). [`expand_runs`] is
//! the exact inverse, and [`LineRuns::collapse`] only returns a result
//! after expanding it back and comparing it with the input byte for
//! byte, so an input that already holds a marker-shaped line (which the
//! inverse would expand) is left unchanged rather than misread.
//!
//! Byte-identical to Python's `lossless_compaction.collapse_runs` /
//! `expand_runs` (for ASCII digit counts), so both sides of the proxy emit the same text for the
//! same input. Python checks "smaller" in characters; the live zone gates
//! on tokens.

use super::text_lines::{join_lines, split_lines};
use crate::transforms::pipeline::traits::{ReformatOutput, ReformatTransform, TransformError};
use crate::transforms::ContentType;

const NAME: &str = "line_runs";
const MARKER_PREFIX: &str = "... (repeated ";
const MARKER_SUFFIX: &str = " times)";

/// See the module docs.
#[derive(Debug, Default, Clone, Copy)]
pub struct LineRuns;

impl LineRuns {
    /// The collapsed text, or `None` when nothing collapses, the result
    /// does not expand back to `text`, or it is not shorter.
    pub fn collapse(&self, text: &str) -> Option<String> {
        let candidate = collapse_runs(text);
        (candidate.len() < text.len()
            && expand_runs(&candidate, text.len()).as_deref() == Some(text))
        .then_some(candidate)
    }
}

/// The raw fold, ungated: every run of N >= 2 identical lines becomes the
/// line plus a `... (repeated N times)` marker.
pub fn collapse_runs(text: &str) -> String {
    let (lines, trailing) = split_lines(text);
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0;
    while i < lines.len() {
        let mut j = i + 1;
        while j < lines.len() && lines[j] == lines[i] {
            j += 1;
        }
        out.push(lines[i].to_string());
        if j - i >= 2 {
            out.push(format!("{MARKER_PREFIX}{}{MARKER_SUFFIX}", j - i));
        }
        i = j;
    }
    join_lines(&out, trailing)
}

/// Exact inverse of the collapse. `None` when the expansion would exceed
/// `max_len` bytes: a marker's count is read from the text, so a marker
/// already in the input could otherwise ask for any amount of output.
pub fn expand_runs(text: &str, max_len: usize) -> Option<String> {
    let (lines, trailing) = split_lines(text);
    let mut out: Vec<&str> = Vec::with_capacity(lines.len());
    let mut used = 0usize;
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let count = lines.get(i + 1).and_then(|next| marker_count(next));
        let (count, step) = count.map_or((1, 1), |n| (n, 2));
        used = used.saturating_add(count.saturating_mul(line.len() + 1));
        if used > max_len + usize::from(!trailing) {
            return None;
        }
        out.extend(std::iter::repeat(line).take(count));
        i += step;
    }
    Some(join_lines(&out, trailing))
}

/// `N` from a `... (repeated N times)` line. ASCII digits only; Python's
/// `\d+` also takes other Unicode digits, which this collapse never writes.
fn marker_count(line: &str) -> Option<usize> {
    let digits = line
        .strip_prefix(MARKER_PREFIX)?
        .strip_suffix(MARKER_SUFFIX)?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

impl ReformatTransform for LineRuns {
    fn name(&self) -> &'static str {
        NAME
    }

    fn applies_to(&self) -> &[ContentType] {
        &[ContentType::BuildOutput, ContentType::PlainText]
    }

    fn apply(&self, content: &str) -> Result<ReformatOutput, TransformError> {
        match self.collapse(content) {
            Some(out) => Ok(ReformatOutput::from_lengths(content.len(), out)),
            None => Err(TransformError::skipped(
                NAME,
                "no run that collapses losslessly",
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collapses_a_run_and_round_trips() {
        let text = "start\nwaiting for lock\nwaiting for lock\nwaiting for lock\nend\n";
        let out = LineRuns.collapse(text).unwrap();
        assert_eq!(
            out,
            "start\nwaiting for lock\n... (repeated 3 times)\nend\n"
        );
        assert_eq!(expand_runs(&out, text.len()).as_deref(), Some(text));
    }

    #[test]
    fn keeps_a_missing_trailing_newline() {
        let text = "still waiting\nstill waiting\nstill waiting";
        let out = LineRuns.collapse(text).unwrap();
        assert_eq!(out, "still waiting\n... (repeated 3 times)");
        assert_eq!(expand_runs(&out, text.len()).as_deref(), Some(text));
    }

    #[test]
    fn declines_when_nothing_repeats_or_it_would_grow() {
        assert_eq!(LineRuns.collapse("a\nb\nc\n"), None);
        // A run of two one-character lines: the marker costs more.
        assert_eq!(LineRuns.collapse("a\na\n"), None);
        assert_eq!(LineRuns.collapse(""), None);
    }

    #[test]
    fn declines_an_input_that_already_holds_a_marker() {
        let text = "boot\n... (repeated 9 times)\nx\nx\nx\nx\nx\nx\n";
        assert_eq!(LineRuns.collapse(text), None);
    }

    #[test]
    fn expansion_is_bounded() {
        assert_eq!(expand_runs("x\n... (repeated 99999999 times)\n", 100), None);
    }

    #[test]
    fn matches_python_collapse_runs_output() {
        // Captured from headroom.transforms.lossless_compaction.collapse_runs.
        let text = "a\na\nb\nccc\nccc\nccc\n\n\n";
        assert_eq!(
            collapse_runs(text),
            "a\n... (repeated 2 times)\nb\nccc\n... (repeated 3 times)\n\n... (repeated 2 times)\n"
        );
    }
}
